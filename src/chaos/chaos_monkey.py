"""
M5 Chaos Forecasting — Chaos Monkey (Random Failures)
======================================================

Models random, independent failures that can occur in real-world data pipelines.

Mathematical Framework
----------------------

All Chaos Monkey perturbations model local, random corruptions while
maintaining the general structure of the data:

    P_chaos(x, y) ≈ P_train(x, y) + small perturbation

Perturbation Types
------------------

A. Missing Data (Bernoulli Mask):
   M_{i,t} ~ Bernoulli(1 - p)
   y'_{i,t} = M_{i,t} ⊙ y_{i,t}
   
   Assumption: Missing Completely At Random (MCAR) — the probability
   of missing a value is independent of observed or unobserved data.

B. Gaussian Noise Injection:
   x'_{i,t} = x_{i,t} + ε,    ε ~ N(0, σ²)
   
   Applied to numeric features (lags, rolling stats).
   σ is scaled relative to each feature's standard deviation.

C. Random Feature Dropout:
   x'_{i,t,j} = x_{i,t,j} · B_j,    B_j ~ Bernoulli(1 - p)
   
   Independently zero out each feature with probability p.

D. Random Batch Corruption:
   Select random fraction f of training rows.
   For selected rows: y' = y + N(0, 2·σ_y)
   
   Simulates data pipeline corruption where some batches of data
   are corrupted during transmission/storage.

Key Assumption: All perturbations are independent across items and time steps.
"""

import numpy as np
import pandas as pd
from typing import Tuple


def apply_missing_data(
    y: np.ndarray,
    p: float,
    seed: int = 42,
) -> np.ndarray:
    """
    Apply Bernoulli missing data mask.
    
    M_{i,t} ~ Bernoulli(1 - p)
    y' = M ⊙ y
    
    Missing values are set to 0 (treating missingness as zero demand).
    
    Parameters
    ----------
    y : np.ndarray
        Target values (sales). Can be 1D or 2D.
    p : float
        Probability of each value being missing (0 < p < 1).
    seed : int
        Random seed for reproducibility.
    
    Returns
    -------
    np.ndarray : corrupted target values (same shape as y)
    """
    rng = np.random.RandomState(seed)
    mask = rng.binomial(1, 1 - p, size=y.shape).astype(y.dtype)
    return y * mask


def apply_noise_injection(
    X: pd.DataFrame,
    feature_cols: list,
    sigma_scale: float,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Inject Gaussian noise into numeric features.
    
    x' = x + ε,   ε ~ N(0, (σ_scale · σ_feature)²)
    
    The noise magnitude is proportional to each feature's standard deviation,
    ensuring perturbation is meaningful regardless of feature scale.
    
    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix.
    feature_cols : list
        Columns to perturb (numeric features only).
    sigma_scale : float
        Noise multiplier relative to feature std.
    seed : int
        Random seed.
    
    Returns
    -------
    pd.DataFrame : copy of X with noise added to specified columns.
    """
    rng = np.random.RandomState(seed)
    X_noisy = X.copy()
    
    for col in feature_cols:
        if col in X_noisy.columns:
            col_std = X_noisy[col].std()
            if col_std > 0:
                noise = rng.normal(0, sigma_scale * col_std, size=len(X_noisy))
                X_noisy[col] = X_noisy[col] + noise
    
    return X_noisy


def apply_feature_dropout(
    X: pd.DataFrame,
    feature_cols: list,
    p: float,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Randomly zero out features.
    
    For each feature j and sample i:
        x'_{i,j} = x_{i,j} · B_{i,j},   B_{i,j} ~ Bernoulli(1 - p)
    
    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix.
    feature_cols : list
        Columns eligible for dropout.
    p : float
        Probability of dropping each feature value.
    seed : int
        Random seed.
    
    Returns
    -------
    pd.DataFrame : copy of X with dropout applied.
    """
    rng = np.random.RandomState(seed)
    X_dropped = X.copy()
    
    for col in feature_cols:
        if col in X_dropped.columns:
            mask = rng.binomial(1, 1 - p, size=len(X_dropped))
            X_dropped[col] = X_dropped[col] * mask
    
    return X_dropped


def apply_batch_corruption(
    X: pd.DataFrame,
    y: np.ndarray,
    fraction: float,
    seed: int = 42,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """
    Corrupt features for a random fraction of test samples.
    
    For selected rows i and all numeric features j:
        x'_{i,j} = x_{i,j} + N(0, (2 · σ_j)²)
    
    This simulates data pipeline corruption where some batches
    of feature data arrive corrupted at inference time.
    
    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix.
    y : np.ndarray
        Target values (returned unchanged).
    fraction : float
        Fraction of rows to corrupt (0 < fraction < 1).
    seed : int
        Random seed.
    
    Returns
    -------
    (X_corrupted, y) : tuple
    """
    rng = np.random.RandomState(seed)
    X_corrupted = X.copy()
    
    n = len(X)
    n_corrupt = int(n * fraction)
    corrupt_idx = rng.choice(n, size=n_corrupt, replace=False)
    
    # Corrupt all numeric columns for selected rows
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    
    for col in numeric_cols:
        col_std = X[col].std()
        if col_std > 0:
            noise = rng.normal(0, 2 * col_std, size=n_corrupt)
            X_corrupted.iloc[corrupt_idx, X_corrupted.columns.get_loc(col)] += noise
    
    return X_corrupted, y


# ═══════════════════════════════════════════════════════════════════════════════
# Unified Interface
# ═══════════════════════════════════════════════════════════════════════════════

CHAOS_MONKEY_REGISTRY = {
    'missing_data': {
        'func': apply_missing_data,
        'target': 'y',        # perturbs target
        'description': 'Bernoulli mask on target values (MCAR)',
    },
    'noise_injection': {
        'func': apply_noise_injection,
        'target': 'X',        # perturbs features
        'description': 'Gaussian noise injection on numeric features',
    },
    'feature_dropout': {
        'func': apply_feature_dropout,
        'target': 'X',        # perturbs features
        'description': 'Random zeroing of feature values',
    },
    'batch_corruption': {
        'func': apply_batch_corruption,
        'target': 'Xy',       # perturbs both
        'description': 'Corrupt random fraction of training targets',
    },
}


def apply_chaos_monkey(
    chaos_type: str,
    X: pd.DataFrame,
    y: np.ndarray,
    feature_cols: list,
    intensity: float,
    seed: int = 42,
    apply_to: str = 'test',
) -> Tuple[pd.DataFrame, np.ndarray]:
    """
    Unified interface for all Chaos Monkey perturbations.
    
    Parameters
    ----------
    chaos_type : str
        One of: 'missing_data', 'noise_injection', 'feature_dropout', 'batch_corruption'
    X : pd.DataFrame
        Feature matrix.
    y : np.ndarray
        Target values.
    feature_cols : list
        Numeric feature columns.
    intensity : float
        Perturbation intensity (meaning depends on chaos_type).
    seed : int
        Random seed.
    apply_to : str
        'train' or 'test' — determines which set is perturbed.
    
    Returns
    -------
    (X_perturbed, y_perturbed) : tuple
    """
    if chaos_type == 'missing_data':
        y_out = apply_missing_data(y, p=intensity, seed=seed)
        return X, y_out
    
    elif chaos_type == 'noise_injection':
        X_out = apply_noise_injection(X, feature_cols, sigma_scale=intensity, seed=seed)
        return X_out, y
    
    elif chaos_type == 'feature_dropout':
        X_out = apply_feature_dropout(X, feature_cols, p=intensity, seed=seed)
        return X_out, y
    
    elif chaos_type == 'batch_corruption':
        X_out, y_out = apply_batch_corruption(X, y, fraction=intensity, seed=seed)
        return X_out, y_out
    
    else:
        raise ValueError(f"Unknown chaos_type: {chaos_type}. "
                         f"Must be one of {list(CHAOS_MONKEY_REGISTRY.keys())}")
