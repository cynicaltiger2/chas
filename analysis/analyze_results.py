"""
M5 Chaos Forecasting — Analysis and Visualization
===================================================

Generates publication-quality plots and deep analysis of chaos engineering
experiment results.

Plots Generated
---------------
1. Performance vs. Failure Intensity — Line plots with error bands
2. Heatmap — Failure type × intensity → RMSE
3. Prediction vs. Actual — Time series under chaos conditions
4. Robustness Radar Chart — R(p) for each failure type
5. Error Variance Analysis — Box plots of per-experiment errors
6. Sensitivity Ranking — Bar chart of failure type degradation
7. Robustness Summary Table — Final formatted table
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import PLOTS_DIR

# ─── Plot Configuration ──────────────────────────────────────────────────────

plt.rcParams.update({
    'figure.figsize': (12, 8),
    'font.size': 12,
    'font.family': 'sans-serif',
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'legend.fontsize': 10,
    'figure.dpi': 150,
    'savefig.dpi': 150,
    'savefig.bbox': 'tight',
    'axes.grid': True,
    'grid.alpha': 0.3,
})

# Color scheme
COLORS = {
    'baseline': '#2ecc71',
    'missing_data': '#e74c3c',
    'noise_injection': '#3498db',
    'feature_dropout': '#9b59b6',
    'batch_corruption': '#f39c12',
    'store_removal': '#1abc9c',
    'temporal_outage': '#e67e22',
    'demand_spike': '#c0392b',
}

FAILURE_LABELS = {
    'baseline': 'Baseline',
    'missing_data': 'Missing Data',
    'noise_injection': 'Noise Injection',
    'feature_dropout': 'Feature Dropout',
    'batch_corruption': 'Batch Corruption',
    'store_removal': 'Store Removal',
    'temporal_outage': 'Temporal Outage',
    'demand_spike': 'Demand Spike',
}


def load_results(csv_path: str = None) -> pd.DataFrame:
    """Load experiment results from CSV."""
    if csv_path is None:
        csv_path = Path(sys.path[0]).parent / "experiments" / "results" / "experiment_results.csv"
        if not csv_path.exists():
            from config import RESULTS_DIR
            csv_path = RESULTS_DIR / "experiment_results.csv"
    
    df = pd.read_csv(csv_path)
    print(f"[Analysis] Loaded {len(df)} results from {csv_path}")
    return df


# ═══════════════════════════════════════════════════════════════════════════════
# Plot 1: Performance vs. Failure Intensity
# ═══════════════════════════════════════════════════════════════════════════════

def plot_performance_vs_intensity(
    results: pd.DataFrame,
    metric: str = 'rmse',
    model: str = 'lgbm',
    save: bool = True,
):
    """
    Line plot showing metric degradation vs. failure intensity.
    
    Each failure type is a separate line, with error bands (±1 std) across seeds.
    """
    fig, ax = plt.subplots(figsize=(14, 8))
    
    df = results[results['model'] == model].copy()
    
    for ft in df['failure_type'].unique():
        if ft == 'baseline':
            continue
        
        ft_data = df[df['failure_type'] == ft]
        grouped = ft_data.groupby('intensity')[metric].agg(['mean', 'std']).reset_index()
        
        color = COLORS.get(ft, '#95a5a6')
        label = FAILURE_LABELS.get(ft, ft)
        
        ax.plot(grouped['intensity'], grouped['mean'],
                'o-', color=color, linewidth=2, markersize=8, label=label)
        ax.fill_between(
            grouped['intensity'],
            grouped['mean'] - grouped['std'],
            grouped['mean'] + grouped['std'],
            alpha=0.2, color=color
        )
    
    # Add baseline reference line
    baseline = df[df['failure_type'] == 'baseline'][metric].mean()
    ax.axhline(y=baseline, color=COLORS['baseline'], linestyle='--',
               linewidth=2, label=f'Baseline ({baseline:.4f})')
    
    ax.set_xlabel('Failure Intensity', fontsize=14)
    ax.set_ylabel(metric.upper(), fontsize=14)
    ax.set_title(f'{model.upper()} — {metric.upper()} vs. Failure Intensity',
                 fontsize=16, fontweight='bold')
    ax.legend(loc='upper left', framealpha=0.9)
    ax.grid(True, alpha=0.3)
    
    if save:
        path = PLOTS_DIR / f'performance_vs_intensity_{metric}_{model}.png'
        fig.savefig(path)
        print(f"[Plot] Saved: {path}")
    
    plt.close(fig)
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
# Plot 2: Heatmap — Failure Type × Intensity
# ═══════════════════════════════════════════════════════════════════════════════

def plot_heatmap(
    results: pd.DataFrame,
    metric: str = 'rmse',
    model: str = 'lgbm',
    save: bool = True,
):
    """
    Heatmap showing metric values across failure types and intensities.
    """
    df = results[(results['model'] == model) & 
                 (results['failure_type'] != 'baseline')].copy()
    
    if df.empty:
        print("[Plot] No chaos results to plot heatmap.")
        return
    
    # Create pivot table
    pivot = df.pivot_table(
        index='failure_type', columns='intensity',
        values=metric, aggfunc='mean'
    )
    
    # Rename index labels
    pivot.index = [FAILURE_LABELS.get(ft, ft) for ft in pivot.index]
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    sns.heatmap(
        pivot, annot=True, fmt='.4f', cmap='YlOrRd',
        linewidths=0.5, ax=ax, cbar_kws={'label': metric.upper()}
    )
    
    ax.set_title(f'{model.upper()} — {metric.upper()} Heatmap\n'
                 f'(Failure Type × Intensity)',
                 fontsize=16, fontweight='bold')
    ax.set_xlabel('Intensity', fontsize=13)
    ax.set_ylabel('Failure Type', fontsize=13)
    
    if save:
        path = PLOTS_DIR / f'heatmap_{metric}_{model}.png'
        fig.savefig(path)
        print(f"[Plot] Saved: {path}")
    
    plt.close(fig)
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
# Plot 3: Robustness Radar Chart
# ═══════════════════════════════════════════════════════════════════════════════

def plot_robustness_radar(
    results: pd.DataFrame,
    model: str = 'lgbm',
    intensity_idx: int = 1,  # Middle intensity
    save: bool = True,
):
    """
    Radar chart showing robustness R(p) across failure types.
    
    R(p) = baseline_metric / chaos_metric
    R = 1.0 means no degradation, R < 1.0 means degradation.
    """
    df = results[(results['model'] == model) & 
                 (results['failure_type'] != 'baseline')].copy()
    
    if df.empty:
        return
    
    # For each failure type, pick the middle intensity
    categories = []
    values = []
    
    for ft in df['failure_type'].unique():
        ft_data = df[df['failure_type'] == ft]
        intensities = sorted(ft_data['intensity'].unique())
        
        idx = min(intensity_idx, len(intensities) - 1)
        target_intensity = intensities[idx]
        
        robustness = ft_data[ft_data['intensity'] == target_intensity][
            'robustness_rmse'
        ].mean()
        
        categories.append(FAILURE_LABELS.get(ft, ft))
        values.append(robustness if not np.isnan(robustness) else 0)
    
    if not categories:
        return
    
    # Radar chart
    N = len(categories)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    values_plot = values + [values[0]]  # Close the polygon
    angles += angles[:1]
    
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
    
    ax.plot(angles, values_plot, 'o-', linewidth=2, color='#e74c3c', markersize=8)
    ax.fill(angles, values_plot, alpha=0.25, color='#e74c3c')
    
    # Reference circle at R = 1.0 (no degradation)
    ref = [1.0] * (N + 1)
    ax.plot(angles, ref, '--', linewidth=1.5, color='#2ecc71', alpha=0.7,
            label='R=1.0 (no degradation)')
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=11)
    ax.set_ylim(0, max(1.2, max(values) * 1.1))
    ax.set_title(f'{model.upper()} — Robustness Radar (R = baseline/chaos)\n'
                 f'R < 1.0 = degradation',
                 fontsize=14, fontweight='bold', pad=20)
    ax.legend(loc='lower right')
    
    if save:
        path = PLOTS_DIR / f'robustness_radar_{model}.png'
        fig.savefig(path)
        print(f"[Plot] Saved: {path}")
    
    plt.close(fig)
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
# Plot 4: Error Variance Analysis (Box Plots)
# ═══════════════════════════════════════════════════════════════════════════════

def plot_error_variance(
    results: pd.DataFrame,
    metric: str = 'rmse',
    model: str = 'lgbm',
    save: bool = True,
):
    """
    Box plots showing error distribution across seeds for each failure type.
    
    This reveals not just mean error, but variance — critical for robustness.
    """
    df = results[results['model'] == model].copy()
    df['label'] = df.apply(
        lambda row: f"{FAILURE_LABELS.get(row['failure_type'], row['failure_type'])}\n"
                     f"(I={row['intensity']})",
        axis=1
    )
    
    fig, ax = plt.subplots(figsize=(16, 8))
    
    # Order by mean metric value
    order = df.groupby('label')[metric].mean().sort_values(ascending=True).index.tolist()
    
    palette = []
    for label in order:
        ft = df[df['label'] == label]['failure_type'].iloc[0]
        palette.append(COLORS.get(ft, '#95a5a6'))
    
    sns.boxplot(data=df, x='label', y=metric, order=order, palette=palette, ax=ax)
    
    ax.set_xlabel('Failure Configuration', fontsize=12)
    ax.set_ylabel(metric.upper(), fontsize=12)
    ax.set_title(f'{model.upper()} — Error Variance Across Seeds\n'
                 f'(Each box = multiple seeds)',
                 fontsize=14, fontweight='bold')
    ax.tick_params(axis='x', rotation=45)
    
    if save:
        path = PLOTS_DIR / f'error_variance_{metric}_{model}.png'
        fig.savefig(path)
        print(f"[Plot] Saved: {path}")
    
    plt.close(fig)
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
# Plot 5: Sensitivity Ranking
# ═══════════════════════════════════════════════════════════════════════════════

def plot_sensitivity_ranking(
    results: pd.DataFrame,
    metric: str = 'rmse',
    model: str = 'lgbm',
    save: bool = True,
):
    """
    Bar chart ranking failure types by worst-case degradation.
    
    Degradation = max_chaos_metric / baseline_metric
    """
    df = results[results['model'] == model].copy()
    
    baseline = df[df['failure_type'] == 'baseline'][metric].mean()
    chaos_df = df[df['failure_type'] != 'baseline']
    
    if chaos_df.empty or baseline == 0:
        return
    
    # Maximum worst-case metric per failure type
    worst_case = chaos_df.groupby('failure_type')[metric].max()
    degradation = (worst_case / baseline).sort_values(ascending=False)
    
    fig, ax = plt.subplots(figsize=(12, 7))
    
    colors = [COLORS.get(ft, '#95a5a6') for ft in degradation.index]
    labels = [FAILURE_LABELS.get(ft, ft) for ft in degradation.index]
    
    bars = ax.barh(range(len(degradation)), degradation.values, color=colors, edgecolor='white')
    ax.set_yticks(range(len(degradation)))
    ax.set_yticklabels(labels, fontsize=12)
    
    # Reference line at 1.0 (no degradation)
    ax.axvline(x=1.0, color='#2ecc71', linestyle='--', linewidth=2,
               label='No degradation')
    
    # Add value labels
    for bar, val in zip(bars, degradation.values):
        ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height() / 2,
                f'{val:.2f}×', va='center', fontsize=11, fontweight='bold')
    
    ax.set_xlabel(f'Worst-Case {metric.upper()} / Baseline {metric.upper()}',
                  fontsize=13)
    ax.set_title(f'{model.upper()} — Sensitivity Ranking\n'
                 f'(Worst-case degradation per failure type)',
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=12)
    ax.invert_yaxis()
    
    if save:
        path = PLOTS_DIR / f'sensitivity_ranking_{metric}_{model}.png'
        fig.savefig(path)
        print(f"[Plot] Saved: {path}")
    
    plt.close(fig)
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
# Plot 6: Model Comparison (if both lgbm and mlp)
# ═══════════════════════════════════════════════════════════════════════════════

def plot_model_comparison(
    results: pd.DataFrame,
    metric: str = 'rmse',
    save: bool = True,
):
    """
    Grouped bar chart comparing models across failure types.
    """
    models = results['model'].unique()
    if len(models) < 2:
        print("[Plot] Only one model found, skipping comparison plot.")
        return
    
    df = results[results['failure_type'] != 'baseline'].copy()
    
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Group by failure type × model, take mean across seeds and intensities
    grouped = df.groupby(['failure_type', 'model'])[metric].mean().unstack()
    
    grouped.index = [FAILURE_LABELS.get(ft, ft) for ft in grouped.index]
    
    grouped.plot(kind='bar', ax=ax, width=0.7, edgecolor='white')
    
    ax.set_xlabel('Failure Type', fontsize=13)
    ax.set_ylabel(f'Mean {metric.upper()}', fontsize=13)
    ax.set_title(f'Model Comparison — {metric.upper()} by Failure Type',
                 fontsize=14, fontweight='bold')
    ax.tick_params(axis='x', rotation=45)
    ax.legend(title='Model')
    
    if save:
        path = PLOTS_DIR / f'model_comparison_{metric}.png'
        fig.savefig(path)
        print(f"[Plot] Saved: {path}")
    
    plt.close(fig)
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
# Plot 7: Robustness Over All Intensities (Multi-panel)
# ═══════════════════════════════════════════════════════════════════════════════

def plot_robustness_curves(
    results: pd.DataFrame,
    model: str = 'lgbm',
    save: bool = True,
):
    """
    Multi-panel plot showing robustness R(p) vs intensity for each failure type.
    """
    df = results[(results['model'] == model) & 
                 (results['failure_type'] != 'baseline')].copy()
    
    failure_types = df['failure_type'].unique()
    n_types = len(failure_types)
    
    if n_types == 0:
        return
    
    n_cols = min(4, n_types)
    n_rows = int(np.ceil(n_types / n_cols))
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
    if n_types == 1:
        axes = np.array([axes])
    axes = axes.ravel()
    
    for i, ft in enumerate(failure_types):
        ax = axes[i]
        ft_data = df[df['failure_type'] == ft]
        
        grouped = ft_data.groupby('intensity')['robustness_rmse'].agg(
            ['mean', 'std']
        ).reset_index()
        
        color = COLORS.get(ft, '#95a5a6')
        
        ax.plot(grouped['intensity'], grouped['mean'],
                'o-', color=color, linewidth=2, markersize=8)
        ax.fill_between(
            grouped['intensity'],
            grouped['mean'] - grouped['std'],
            grouped['mean'] + grouped['std'],
            alpha=0.2, color=color
        )
        
        ax.axhline(y=1.0, color='#2ecc71', linestyle='--', alpha=0.7)
        ax.set_title(FAILURE_LABELS.get(ft, ft), fontsize=12, fontweight='bold')
        ax.set_xlabel('Intensity')
        ax.set_ylabel('R(p)')
        ax.set_ylim(0, max(1.3, grouped['mean'].max() * 1.1))
        ax.grid(True, alpha=0.3)
    
    # Hide unused subplots
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)
    
    fig.suptitle(f'{model.upper()} — Robustness R(p) = Baseline/Chaos RMSE',
                 fontsize=16, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    
    if save:
        path = PLOTS_DIR / f'robustness_curves_{model}.png'
        fig.savefig(path)
        print(f"[Plot] Saved: {path}")
    
    plt.close(fig)
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
# Master Analysis Function
# ═══════════════════════════════════════════════════════════════════════════════

def run_analysis(results: pd.DataFrame = None, csv_path: str = None):
    """
    Run all analysis and generate all plots.
    
    Parameters
    ----------
    results : pd.DataFrame, optional
        Pre-loaded results. If None, loads from CSV.
    csv_path : str, optional
        Path to results CSV.
    """
    if results is None:
        results = load_results(csv_path)
    
    print("\n" + "=" * 70)
    print("PHASE 4: ANALYSIS AND VISUALIZATION")
    print("=" * 70)
    
    models = results['model'].unique()
    
    for model in models:
        print(f"\n--- Generating plots for {model.upper()} ---")
        
        # 1. Performance vs Intensity
        for metric in ['rmse', 'mae']:
            plot_performance_vs_intensity(results, metric=metric, model=model)
        
        # 2. Heatmap
        for metric in ['rmse', 'mae']:
            plot_heatmap(results, metric=metric, model=model)
        
        # 3. Robustness radar
        plot_robustness_radar(results, model=model)
        
        # 4. Error variance
        plot_error_variance(results, model=model)
        
        # 5. Sensitivity ranking
        plot_sensitivity_ranking(results, model=model)
        
        # 6. Robustness curves
        plot_robustness_curves(results, model=model)
    
    # 7. Model comparison (if multiple models)
    if len(models) > 1:
        plot_model_comparison(results)
    
    # ────────────────────────────────────────────────────────────────────────
    # Print Summary Table
    # ────────────────────────────────────────────────────────────────────────
    
    print("\n" + "=" * 70)
    print("FINAL RESULTS TABLE")
    print("=" * 70)
    
    summary = results.groupby(['model', 'failure_type', 'intensity']).agg({
        'rmse': ['mean', 'std'],
        'mae': ['mean', 'std'],
        'wrmsse': ['mean', 'std'],
        'robustness_rmse': 'mean',
    }).reset_index()
    
    summary.columns = ['_'.join(c).strip('_') for c in summary.columns]
    
    pd.set_option('display.max_columns', 20)
    pd.set_option('display.width', 200)
    pd.set_option('display.float_format', '{:.4f}'.format)
    print(summary.to_string(index=False))
    
    # ────────────────────────────────────────────────────────────────────────
    # Key Insights
    # ────────────────────────────────────────────────────────────────────────
    
    print("\n" + "=" * 70)
    print("KEY INSIGHTS")
    print("=" * 70)
    
    for model in models:
        model_df = results[(results['model'] == model) & 
                           (results['failure_type'] != 'baseline')]
        
        if model_df.empty:
            continue
        
        baseline_rmse = results[
            (results['model'] == model) & 
            (results['failure_type'] == 'baseline')
        ]['rmse'].mean()
        
        # Most damaging failure type
        worst = model_df.groupby('failure_type')['rmse'].max()
        most_damaging = worst.idxmax()
        
        # Most robust failure type  
        least_damaging = worst.idxmin()
        
        # Robustness range
        r_min = model_df['robustness_rmse'].min()
        r_max = model_df['robustness_rmse'].max()
        
        print(f"\n{model.upper()} Model:")
        print(f"  Baseline RMSE: {baseline_rmse:.4f}")
        print(f"  Most damaging failure: {FAILURE_LABELS.get(most_damaging, most_damaging)} "
              f"(worst RMSE: {worst[most_damaging]:.4f}, "
              f"{worst[most_damaging]/baseline_rmse:.1f}× baseline)")
        print(f"  Least damaging failure: {FAILURE_LABELS.get(least_damaging, least_damaging)} "
              f"(worst RMSE: {worst[least_damaging]:.4f}, "
              f"{worst[least_damaging]/baseline_rmse:.1f}× baseline)")
        print(f"  Robustness range: R ∈ [{r_min:.3f}, {r_max:.3f}]")
        
        # Sensitivity analysis
        print(f"\n  Sensitivity Analysis:")
        for ft in model_df['failure_type'].unique():
            ft_data = model_df[model_df['failure_type'] == ft]
            intensities = sorted(ft_data['intensity'].unique())
            if len(intensities) >= 2:
                low = ft_data[ft_data['intensity'] == intensities[0]]['rmse'].mean()
                high = ft_data[ft_data['intensity'] == intensities[-1]]['rmse'].mean()
                gradient = (high - low) / (intensities[-1] - intensities[0]) if intensities[-1] != intensities[0] else 0
                print(f"    {FAILURE_LABELS.get(ft, ft):20s}: "
                      f"RMSE {low:.4f} → {high:.4f} "
                      f"(gradient: {gradient:.4f} per unit intensity)")
    
    print(f"\nAll plots saved to: {PLOTS_DIR}")
    
    return summary


if __name__ == '__main__':
    run_analysis()
