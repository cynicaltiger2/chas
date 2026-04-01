"""
M5 Chaos Forecasting — Main Entry Point
=========================================

End-to-end pipeline for chaos engineering experiments on M5 forecasting models.

Usage:
    python main.py --mode all                    # Full pipeline
    python main.py --mode preprocess             # Data loading + feature engineering only
    python main.py --mode train --model lgbm     # Train specific model
    python main.py --mode experiment             # Run chaos experiments only
    python main.py --mode analyze                # Generate plots from saved results
    python main.py --mode all --sample 100       # Use top-100 items (faster)

Mathematical Problem Formulation
---------------------------------

We consider the time series forecasting problem:

    y_{i,t} = sales of item i at time t

The goal is to predict:

    ŷ_{i,t+h} = f(x_{i,t}, x_{i,t-1}, ..., x_{i,t-L})

where:
    - x_{i,t} = feature vector (lags, rolling stats, calendar, price)
    - h = forecast horizon = 28 days
    - L = maximum lag = 28 days

Assumptions:
    1. Stochastic demand: y ~ P(y | history)
    2. Temporal dependency captured via lag features
    3. Before chaos: P_train(x,y) ≈ P_test(x,y)
    4. MCAR for missing data perturbations
    5. Independent perturbations across items/time

Chaos Engineering Framework:
    Chaos Monkey: Local random failures (noise, dropout, missing data)
    Chaos Kong:   Large-scale distribution shifts (store removal, demand spikes)

Evaluation:
    Primary: WRMSSE (Weighted Root Mean Squared Scaled Error)
    Secondary: RMSE, MAE
    Robustness: R(p) = Performance_baseline / Performance_chaos
"""

import argparse
import sys
import os
from pathlib import Path

# Ensure project root is on path
PROJECT_ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

from config import set_global_seed, DEFAULT_SEED, SAMPLE_N_ITEMS


def parse_args():
    parser = argparse.ArgumentParser(
        description='M5 Chaos Forecasting — Chaos Engineering for Time Series',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --mode all                    # Full pipeline
  python main.py --mode all --sample 100       # Quick run with 100 items
  python main.py --mode train --model lgbm mlp # Train both models
  python main.py --mode experiment             # Run chaos experiments
  python main.py --mode analyze                # Generate analysis plots
        """
    )
    
    parser.add_argument(
        '--mode', type=str,
        choices=['preprocess', 'train', 'experiment', 'analyze', 'all'],
        default='all',
        help='Pipeline stage to run (default: all)'
    )
    
    parser.add_argument(
        '--model', type=str, nargs='+',
        choices=['lgbm', 'mlp', 'both'],
        default=['lgbm', 'mlp'],
        help='Model(s) to train/evaluate (default: lgbm mlp)'
    )
    
    parser.add_argument(
        '--sample', type=int, default=None,
        help='Number of top items to sample (None = full dataset)'
    )
    
    parser.add_argument(
        '--seed', type=int, default=DEFAULT_SEED,
        help=f'Random seed (default: {DEFAULT_SEED})'
    )
    
    parser.add_argument(
        '--failures', type=str, nargs='+', default=None,
        help='Specific failure types to test (default: all)'
    )
    
    parser.add_argument(
        '--skip-cache', action='store_true',
        help='Skip cached processed data and reprocess from scratch'
    )
    
    return parser.parse_args()


def run_preprocess(sample_n=None, skip_cache=False):
    """Run data preprocessing only."""
    from src.data_loader import load_and_preprocess
    from src.feature_engineering import engineer_features
    from config import DATA_PROCESSED_DIR
    
    if skip_cache:
        # Remove cached files
        for f in DATA_PROCESSED_DIR.glob("*.parquet"):
            f.unlink()
            print(f"[Main] Removed cache: {f}")
    
    data = load_and_preprocess(sample_n=sample_n)
    df, feature_cols = engineer_features(data['df'], cache=True)
    
    print(f"\n[Main] Preprocessing complete.")
    print(f"  Shape: {df.shape}")
    print(f"  Features: {len(feature_cols)}")
    print(f"  Feature list: {feature_cols}")
    
    return data, df, feature_cols


def run_train(model_names, sample_n=None):
    """Train models."""
    from src.pipeline.experiment_runner import ExperimentRunner
    
    runner = ExperimentRunner(sample_n=sample_n)
    runner.load_data()
    runner.train_models(model_names=model_names)
    
    return runner


def run_experiments(model_names=None, failure_types=None, sample_n=None):
    """Run chaos engineering experiments."""
    from src.pipeline.experiment_runner import ExperimentRunner
    
    runner = ExperimentRunner(sample_n=sample_n)
    runner.load_data()
    runner.train_models(model_names=model_names)
    results = runner.run_experiments(
        model_names=model_names,
        failure_types=failure_types,
    )
    
    return runner, results


def run_analyze(csv_path=None):
    """Generate analysis and plots."""
    from analysis.analyze_results import run_analysis
    run_analysis(csv_path=csv_path)


def main():
    args = parse_args()
    
    # Set global seed
    set_global_seed(args.seed)
    
    # Resolve model names
    model_names = args.model
    if 'both' in model_names:
        model_names = ['lgbm', 'mlp']
    
    sample_n = args.sample or SAMPLE_N_ITEMS
    
    print("╔" + "═" * 68 + "╗")
    print("║" + " M5 CHAOS FORECASTING".center(68) + "║")
    print("║" + " Chaos Engineering for Time Series Robustness".center(68) + "║")
    print("╚" + "═" * 68 + "╝")
    print(f"\n  Mode:    {args.mode}")
    print(f"  Models:  {model_names}")
    print(f"  Sample:  {sample_n or 'Full dataset'}")
    print(f"  Seed:    {args.seed}")
    print(f"  Failures: {args.failures or 'All'}")
    print()
    
    if args.mode == 'preprocess':
        run_preprocess(sample_n=sample_n, skip_cache=args.skip_cache)
    
    elif args.mode == 'train':
        run_train(model_names=model_names, sample_n=sample_n)
    
    elif args.mode == 'experiment':
        run_experiments(
            model_names=model_names,
            failure_types=args.failures,
            sample_n=sample_n,
        )
    
    elif args.mode == 'analyze':
        run_analyze()
    
    elif args.mode == 'all':
        runner, results = run_experiments(
            model_names=model_names,
            failure_types=args.failures,
            sample_n=sample_n,
        )
        run_analyze()
    
    print("\n" + "=" * 70)
    print("PIPELINE COMPLETE")
    print("=" * 70)


if __name__ == '__main__':
    main()
