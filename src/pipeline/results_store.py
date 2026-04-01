"""
M5 Chaos Forecasting — Results Store
======================================

DataFrame-based storage for experiment results.

Schema:
    experiment_id | model | failure_type | intensity | seed |
    wrmsse | rmse | mae | robustness_wrmsse | robustness_rmse | robustness_mae |
    runtime_sec | timestamp
"""

import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config import RESULTS_DIR


class ResultsStore:
    """
    Stores and manages experiment results.
    
    Results are stored in a pandas DataFrame and can be saved/loaded from CSV.
    Supports appending new results and computing robustness metrics.
    """
    
    COLUMNS = [
        'experiment_id', 'model', 'failure_type', 'intensity', 'seed',
        'wrmsse', 'rmse', 'mae',
        'robustness_wrmsse', 'robustness_rmse', 'robustness_mae',
        'n_test_samples', 'runtime_sec', 'timestamp',
    ]
    
    def __init__(self, name: str = 'experiment_results'):
        self.name = name
        self.results = pd.DataFrame(columns=self.COLUMNS)
        self.csv_path = RESULTS_DIR / f"{name}.csv"
    
    def add_result(
        self,
        experiment: dict,
        metrics: dict,
        runtime_sec: float = 0.0,
        n_test_samples: int = 0,
    ):
        """
        Add a single experiment result.
        
        Parameters
        ----------
        experiment : dict
            Experiment spec with: experiment_id, model, failure_type, intensity, seed
        metrics : dict
            Metrics with: wrmsse, rmse, mae
        runtime_sec : float
            Experiment runtime in seconds.
        n_test_samples : int
            Number of test samples.
        """
        row = {
            'experiment_id': experiment.get('experiment_id', len(self.results)),
            'model': experiment['model'],
            'failure_type': experiment['failure_type'],
            'intensity': experiment['intensity'],
            'seed': experiment['seed'],
            'wrmsse': metrics.get('wrmsse', np.nan),
            'rmse': metrics.get('rmse', np.nan),
            'mae': metrics.get('mae', np.nan),
            'robustness_wrmsse': np.nan,  # computed after baselines
            'robustness_rmse': np.nan,
            'robustness_mae': np.nan,
            'n_test_samples': n_test_samples,
            'runtime_sec': runtime_sec,
            'timestamp': datetime.now().isoformat(),
        }
        
        self.results = pd.concat(
            [self.results, pd.DataFrame([row])],
            ignore_index=True
        )
    
    def compute_robustness(self):
        """
        Compute robustness metric R(p) for each experiment:
        
        R(p) = Performance_baseline / Performance_chaos
        
        For metrics where lower is better (WRMSSE, RMSE, MAE):
            R(p) = baseline_metric / chaos_metric
        
        R(p) = 1.0 means no degradation
        R(p) < 1.0 means degradation (lower = worse)
        """
        for model in self.results['model'].unique():
            model_mask = self.results['model'] == model
            
            # Get baseline metrics (average across seeds)
            baseline_mask = model_mask & (self.results['failure_type'] == 'baseline')
            
            if baseline_mask.sum() == 0:
                continue
            
            baseline_wrmsse = self.results.loc[baseline_mask, 'wrmsse'].mean()
            baseline_rmse = self.results.loc[baseline_mask, 'rmse'].mean()
            baseline_mae = self.results.loc[baseline_mask, 'mae'].mean()
            
            # Compute robustness for chaos experiments
            chaos_mask = model_mask & (self.results['failure_type'] != 'baseline')
            
            for idx in self.results[chaos_mask].index:
                w = self.results.loc[idx, 'wrmsse']
                r = self.results.loc[idx, 'rmse']
                m = self.results.loc[idx, 'mae']
                
                self.results.loc[idx, 'robustness_wrmsse'] = (
                    baseline_wrmsse / w if w > 0 else 0.0
                )
                self.results.loc[idx, 'robustness_rmse'] = (
                    baseline_rmse / r if r > 0 else 0.0
                )
                self.results.loc[idx, 'robustness_mae'] = (
                    baseline_mae / m if m > 0 else 0.0
                )
            
            # Baselines have robustness = 1.0
            for idx in self.results[baseline_mask].index:
                self.results.loc[idx, 'robustness_wrmsse'] = 1.0
                self.results.loc[idx, 'robustness_rmse'] = 1.0
                self.results.loc[idx, 'robustness_mae'] = 1.0
    
    def save(self):
        """Save results to CSV."""
        self.results.to_csv(self.csv_path, index=False)
        print(f"[ResultsStore] Saved {len(self.results)} results to {self.csv_path}")
    
    def load(self) -> pd.DataFrame:
        """Load results from CSV."""
        if self.csv_path.exists():
            self.results = pd.read_csv(self.csv_path)
            print(f"[ResultsStore] Loaded {len(self.results)} results from {self.csv_path}")
        else:
            print(f"[ResultsStore] No saved results found at {self.csv_path}")
        return self.results
    
    def get_summary(self) -> pd.DataFrame:
        """
        Get summary statistics grouped by (model, failure_type, intensity).
        
        Returns DataFrame with mean and std of metrics across seeds.
        """
        group_cols = ['model', 'failure_type', 'intensity']
        metric_cols = ['wrmsse', 'rmse', 'mae',
                       'robustness_wrmsse', 'robustness_rmse', 'robustness_mae']
        
        summary = self.results.groupby(group_cols)[metric_cols].agg(
            ['mean', 'std']
        ).reset_index()
        
        # Flatten column names
        summary.columns = [
            '_'.join(col).strip('_') if isinstance(col, tuple) else col
            for col in summary.columns
        ]
        
        return summary
    
    def get_baseline_metrics(self, model: str = 'lgbm') -> dict:
        """Get average baseline metrics for a model."""
        mask = (self.results['model'] == model) & \
               (self.results['failure_type'] == 'baseline')
        
        if mask.sum() == 0:
            return {'wrmsse': np.nan, 'rmse': np.nan, 'mae': np.nan}
        
        return {
            'wrmsse': self.results.loc[mask, 'wrmsse'].mean(),
            'rmse': self.results.loc[mask, 'rmse'].mean(),
            'mae': self.results.loc[mask, 'mae'].mean(),
        }
