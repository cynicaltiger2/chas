"""
M5 Chaos Forecasting — Chaos Kong (Large-Scale Failures)
=========================================================

Models catastrophic, large-scale failures that cause significant
distribution shift between training and test conditions.

Mathematical Framework
----------------------

Chaos Kong perturbations model COVARIATE SHIFT:

    P_train(X, Y) ≠ P_test(X, Y)

Unlike Chaos Monkey (local random noise), Chaos Kong removes or
drastically alters entire structural components of the data,
breaking the stationarity assumption.

Perturbation Types
------------------

A. Store/Category Removal:
   Remove all data from k stores or departments.
   
   Formally: Let S ⊂ {stores} with |S| = k.
   Then: X_test = X_test[store ∉ S, :]
   
   This simulates: store shutdown, regional supply disruption,
   or data feed failure from specific locations.

B. Temporal Outage:
   Zero out sales for a contiguous window of Δ days:
   y'_{i,t} = 0  ∀ t ∈ [t₀, t₀ + Δ]
   
   Simulates: system outages, complete demand collapse,
   or natural disasters affecting entire regions.

C. Demand Spike:
   Multiply demand by factor α for a fraction of items:
   y'_{i,t} = α · y_{i,t}  for i ∈ S_spike
   
   |S_spike| / |all items| = spike_fraction
   α >> 1 (e.g., 2, 5, 10)
   
   Simulates: panic buying, viral products, promotional surges.

Key Assumption: These perturbations break the i.i.d. assumption
and test the model's ability to extrapolate under distribution shift.
"""

import numpy as np
import pandas as pd
from typing import Tuple, List


def apply_store_removal(
    df: pd.DataFrame,
    n_stores: int,
    seed: int = 42,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Remove all data from n_stores randomly selected stores.
    
    This simulates complete store shutdown: no training data from
    these stores is available, and the model must generalize from
    remaining stores.
    
    Parameters
    ----------
    df : pd.DataFrame
        Long-format data with 'store_id' column.
    n_stores : int
        Number of stores to remove.
    seed : int
        Random seed.
    
    Returns
    -------
    (df_filtered, removed_stores) : tuple
        df_filtered : data without the removed stores
        removed_stores : list of removed store_id values
    """
    rng = np.random.RandomState(seed)
    all_stores = df['store_id'].unique()
    
    n_to_remove = min(n_stores, len(all_stores) - 1)  # keep at least 1 store
    removed_stores = rng.choice(all_stores, size=n_to_remove, replace=False).tolist()
    
    df_filtered = df[~df['store_id'].isin(removed_stores)].copy()
    
    print(f"[ChaosKong] Removed {len(removed_stores)} stores: {removed_stores}")
    print(f"[ChaosKong] Remaining data: {len(df_filtered):,} rows "
          f"(from {len(df):,})")
    
    return df_filtered, removed_stores


def apply_category_removal(
    df: pd.DataFrame,
    categories: List[str] = None,
    n_depts: int = None,
    seed: int = 42,
) -> Tuple[pd.DataFrame, list]:
    """
    Remove all data from specified categories or departments.
    
    Parameters
    ----------
    df : pd.DataFrame
        Long-format data.
    categories : list of str, optional
        Specific category names to remove.
    n_depts : int, optional
        Number of departments to randomly remove.
    seed : int
    
    Returns
    -------
    (df_filtered, removed) : tuple
    """
    rng = np.random.RandomState(seed)
    
    if categories is not None:
        removed = categories
        df_filtered = df[~df['cat_id'].isin(categories)].copy()
    elif n_depts is not None:
        all_depts = df['dept_id'].unique()
        n_to_remove = min(n_depts, len(all_depts) - 1)
        removed = rng.choice(all_depts, size=n_to_remove, replace=False).tolist()
        df_filtered = df[~df['dept_id'].isin(removed)].copy()
    else:
        raise ValueError("Specify either 'categories' or 'n_depts'.")
    
    print(f"[ChaosKong] Removed: {removed}")
    return df_filtered, removed


def apply_temporal_outage(
    y_matrix: np.ndarray,
    outage_days: int,
    start_offset: int = None,
    seed: int = 42,
) -> np.ndarray:
    """
    Zero out sales for a contiguous time window.
    
    y'_{i,t} = 0  ∀ t ∈ [t₀, t₀ + Δ]
    
    The outage window is placed randomly within the data range,
    or at a specified offset from the end of the training period.
    
    Parameters
    ----------
    y_matrix : np.ndarray of shape (n_series, n_days)
        Wide-format sales data.
    outage_days : int (Δ)
        Duration of the outage.
    start_offset : int, optional
        If specified, outage starts at (n_days - start_offset).
        If None, randomly placed in the last 1/3 of the data.
    seed : int
    
    Returns
    -------
    np.ndarray : modified sales matrix with outage window zeroed out.
    """
    rng = np.random.RandomState(seed)
    n_series, n_days = y_matrix.shape
    
    y_out = y_matrix.copy()
    
    if start_offset is not None:
        t0 = max(0, n_days - start_offset)
    else:
        # Place outage in the last third of the data
        earliest_start = max(0, n_days - n_days // 3)
        latest_start = max(0, n_days - outage_days)
        if earliest_start >= latest_start:
            t0 = latest_start
        else:
            t0 = rng.randint(earliest_start, latest_start + 1)
    
    t_end = min(t0 + outage_days, n_days)
    
    y_out[:, t0:t_end] = 0
    
    print(f"[ChaosKong] Temporal outage: days [{t0}, {t_end}] "
          f"({t_end - t0} days zeroed, {n_series} series)")
    
    return y_out


def apply_demand_spike(
    y: np.ndarray,
    alpha: float,
    spike_fraction: float = 0.1,
    seed: int = 42,
    series_ids: np.ndarray = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply demand spike to a fraction of items.
    
    y'_i = α · y_i  for a random fraction of series
    
    Parameters
    ----------
    y : np.ndarray
        Target values. Can be 1D (flat) or 2D (n_series × h).
    alpha : float
        Demand multiplier (α >> 1 for spikes).
    spike_fraction : float
        Fraction of series to spike.
    seed : int
    series_ids : np.ndarray, optional
        Series identifiers for consistent selection.
    
    Returns
    -------
    (y_spiked, spiked_mask) : tuple
        y_spiked : array with spikes applied
        spiked_mask : boolean array indicating which items were spiked
    """
    rng = np.random.RandomState(seed)
    y_spiked = y.copy().astype(np.float64)
    
    if y.ndim == 2:
        n_series = y.shape[0]
        n_spike = max(1, int(n_series * spike_fraction))
        spike_idx = rng.choice(n_series, size=n_spike, replace=False)
        
        spiked_mask = np.zeros(n_series, dtype=bool)
        spiked_mask[spike_idx] = True
        
        y_spiked[spike_idx] = y_spiked[spike_idx] * alpha
    else:
        # For 1D: spike random positions
        n = len(y)
        n_spike = max(1, int(n * spike_fraction))
        spike_idx = rng.choice(n, size=n_spike, replace=False)
        
        spiked_mask = np.zeros(n, dtype=bool)
        spiked_mask[spike_idx] = True
        
        y_spiked[spike_idx] = y_spiked[spike_idx] * alpha
    
    print(f"[ChaosKong] Demand spike: α={alpha}, "
          f"{spiked_mask.sum()}/{len(spiked_mask)} items spiked")
    
    return y_spiked, spiked_mask


# ═══════════════════════════════════════════════════════════════════════════════
# Unified Interface
# ═══════════════════════════════════════════════════════════════════════════════

CHAOS_KONG_REGISTRY = {
    'store_removal': {
        'func': apply_store_removal,
        'description': 'Remove entire stores from dataset',
    },
    'temporal_outage': {
        'func': apply_temporal_outage,
        'description': 'Zero out contiguous time window',
    },
    'demand_spike': {
        'func': apply_demand_spike,
        'description': 'Multiply demand by large factor for subset of items',
    },
}
