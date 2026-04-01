"""
M5 Chaos Forecasting — Fault Injection Testing (Systematic)
=============================================================

Defines parameterized, reproducible experiments for chaos engineering.

Each experiment is formally defined as a tuple:

    E_k = (model, failure_type, intensity, seed)

This module:
1. Enumerates all experiment combinations from config
2. Uses fixed random seeds for reproducibility
3. Applies the appropriate chaos perturbation
4. Returns perturbed data ready for model evaluation

Design Principle: The fault injection layer is stateless and deterministic.
Given the same (failure_type, intensity, seed), it always produces the
same perturbation, enabling reproducible research.
"""

import numpy as np
import pandas as pd
from itertools import product
from typing import List, Dict, Tuple

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config import (
    FAILURE_TYPES, FAILURE_INTENSITIES, RANDOM_SEEDS, DEMAND_SPIKE_FRAC
)
from src.chaos.chaos_monkey import apply_chaos_monkey
from src.chaos.chaos_kong import (
    apply_store_removal, apply_temporal_outage, apply_demand_spike
)


def enumerate_experiments(
    models: List[str] = None,
    failure_types: List[str] = None,
    seeds: List[int] = None,
) -> List[Dict]:
    """
    Enumerate all experiment configurations.
    
    E_k = (model, failure_type, intensity, seed)
    
    Parameters
    ----------
    models : list of str
        Model names (e.g., ['lgbm', 'mlp']).
    failure_types : list of str
        Chaos types to test. Default: all.
    seeds : list of int
        Random seeds. Default: from config.
    
    Returns
    -------
    list of dicts, each with keys:
        'model', 'failure_type', 'intensity', 'seed', 'experiment_id'
    """
    models = models or ['lgbm']
    failure_types = failure_types or FAILURE_TYPES
    seeds = seeds or RANDOM_SEEDS
    
    experiments = []
    exp_id = 0
    
    # Baseline (no chaos)
    for model in models:
        for seed in seeds:
            experiments.append({
                'experiment_id': exp_id,
                'model': model,
                'failure_type': 'baseline',
                'intensity': 0.0,
                'seed': seed,
            })
            exp_id += 1
    
    # Chaos experiments
    for model in models:
        for ft in failure_types:
            intensities = FAILURE_INTENSITIES.get(ft, [0.0])
            for intensity in intensities:
                for seed in seeds:
                    experiments.append({
                        'experiment_id': exp_id,
                        'model': model,
                        'failure_type': ft,
                        'intensity': intensity,
                        'seed': seed,
                    })
                    exp_id += 1
    
    print(f"[FaultInjection] Enumerated {len(experiments)} experiments "
          f"({len(models)} models × {len(failure_types)} failures × "
          f"{sum(len(FAILURE_INTENSITIES.get(ft, [0])) for ft in failure_types)} "
          f"intensities × {len(seeds)} seeds + baselines)")
    
    return experiments


def inject_fault(
    experiment: Dict,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    feature_cols: list,
    df_full: pd.DataFrame = None,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """
    Apply the specified fault injection to test data.
    
    Parameters
    ----------
    experiment : dict
        Experiment specification with 'failure_type', 'intensity', 'seed'.
    X_test : pd.DataFrame
        Test feature matrix.
    y_test : np.ndarray
        Test target values.
    feature_cols : list
        Numeric feature columns.
    df_full : pd.DataFrame, optional
        Full dataset (needed for Chaos Kong store removal).
    
    Returns
    -------
    (X_perturbed, y_perturbed) : tuple
    """
    ft = experiment['failure_type']
    intensity = experiment['intensity']
    seed = experiment['seed']
    
    if ft == 'baseline':
        return X_test, y_test
    
    # Chaos Monkey perturbations
    if ft == 'missing_data':
        # Missing data: apply Bernoulli mask to lag/rolling FEATURES
        # (simulating missing historical sales used to compute these features)
        lag_roll_cols = [c for c in feature_cols if any(
            c.startswith(p) for p in ('lag_', 'rmean_', 'rstd_')
        )]
        from src.chaos.chaos_monkey import apply_feature_dropout
        X_out = apply_feature_dropout(X_test, lag_roll_cols, p=intensity, seed=seed)
        return X_out, y_test
    
    if ft in ('noise_injection', 'feature_dropout', 'batch_corruption'):
        return apply_chaos_monkey(
            chaos_type=ft,
            X=X_test,
            y=y_test,
            feature_cols=feature_cols,
            intensity=intensity,
            seed=seed,
        )
    
    # Chaos Kong perturbations
    if ft == 'demand_spike':
        y_spiked, _ = apply_demand_spike(
            y=y_test,
            alpha=intensity,
            spike_fraction=DEMAND_SPIKE_FRAC,
            seed=seed,
        )
        return X_test, y_spiked
    
    if ft == 'temporal_outage':
        # For temporal outage on test data: zero out a window
        # intensity = number of days to zero out
        n = len(y_test)
        rng = np.random.RandomState(seed)
        n_zero = min(int(intensity / 28 * n), n)  # proportional to horizon
        zero_idx = rng.choice(n, size=n_zero, replace=False)
        y_out = y_test.copy()
        y_out[zero_idx] = 0
        return X_test, y_out
    
    if ft == 'store_removal':
        # For store removal: remove stores from test data
        # intensity = number of stores to remove
        if 'store_id' in X_test.columns:
            rng = np.random.RandomState(seed)
            all_stores = X_test['store_id'].unique()
            n_remove = min(int(intensity), len(all_stores) - 1)
            removed = rng.choice(all_stores, size=n_remove, replace=False)
            keep_mask = ~X_test['store_id'].isin(removed)
            return X_test[keep_mask].copy(), y_test[keep_mask.values]
        elif 'store_id_enc' in X_test.columns:
            rng = np.random.RandomState(seed)
            all_stores = X_test['store_id_enc'].unique()
            n_remove = min(int(intensity), len(all_stores) - 1)
            removed = rng.choice(all_stores, size=n_remove, replace=False)
            keep_mask = ~X_test['store_id_enc'].isin(removed)
            return X_test[keep_mask].copy(), y_test[keep_mask.values]
        else:
            print(f"[FaultInjection] WARNING: store_id not in test data, "
                  f"skipping store_removal")
            return X_test, y_test
    
    raise ValueError(f"Unknown failure_type: {ft}")


def get_experiment_label(experiment: Dict) -> str:
    """
    Get a human-readable label for an experiment.
    """
    ft = experiment['failure_type']
    intensity = experiment['intensity']
    
    labels = {
        'baseline': 'Baseline (no chaos)',
        'missing_data': f'Missing Data (p={intensity})',
        'noise_injection': f'Noise (σ={intensity})',
        'feature_dropout': f'Feature Dropout (p={intensity})',
        'batch_corruption': f'Batch Corruption (f={intensity})',
        'store_removal': f'Store Removal (n={int(intensity)})',
        'temporal_outage': f'Temporal Outage (Δ={int(intensity)}d)',
        'demand_spike': f'Demand Spike (α={intensity})',
    }
    
    return labels.get(ft, f'{ft}({intensity})')
