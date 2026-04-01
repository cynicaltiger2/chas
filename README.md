# M5 Chaos Forecasting

## Chaos Engineering for Time Series Forecasting Robustness

A research-level implementation of chaos engineering techniques applied to the M5 Forecasting dataset (Walmart sales data), evaluating model robustness under controlled distribution shifts.

---

## 1. Problem Formulation

### 1.1 Time Series Forecasting Problem

We consider `N = 30,490` item-store time series over `T = 1,913` days:

```
y_{i,t} = unit sales of item i at time t,    i ∈ {1,...,N}, t ∈ {1,...,T}
```

The forecasting objective is:

```
ŷ_{i,t+h} = f(x_{i,t}, x_{i,t-1}, ..., x_{i,t-L})
```

where:
- `h = 28` (forecast horizon in days)
- `L = 28` (maximum lag lookback)
- `x_{i,t}` = feature vector constructed from historical sales, calendar, and price data

### 1.2 Feature Vector Construction

For item `i` at time `t`:

| Feature Type | Formula | Parameters |
|-------------|---------|------------|
| Lag features | `x^(lag_k) = y_{i,t-k}` | k ∈ {7, 14, 21, 28} |
| Rolling mean | `x^(rmean_w) = (1/w) Σ_{j=1}^{w} y_{i,t-j}` | w ∈ {7, 14, 28} |
| Rolling std | `x^(rstd_w) = sqrt((1/(w-1)) Σ(y_{i,t-j} - ȳ)²)` | w ∈ {7, 14, 28} |
| Calendar | weekday, month, year, event flags, SNAP | — |
| Price | sell_price, price_momentum, price_norm | — |
| Categorical | item_id, dept_id, cat_id, store_id, state_id | label-encoded |

### 1.3 Assumptions

1. **Stochastic demand**: `y_{i,t} ~ P(y | H_t)` where `H_t` is the historical information set
2. **Temporal dependency**: Captured through lag features (partial autoregressive structure)
3. **Stationarity** (pre-chaos): `P_train(X,Y) ≈ P_test(X,Y)`
4. **MCAR** for Chaos Monkey: Missing data is independent of observed/unobserved values
5. **Independent perturbations**: Chaos effects are independent across items and time steps
6. **Point forecasts**: No uncertainty quantification (deterministic predictions)

---

## 2. Models

### 2.1 LightGBM (Gradient Boosted Trees)

Additive ensemble of decision trees:

```
ŷ = Σ_{m=1}^{M} η · f_m(x)
```

Objective:
```
L = Σ (y - ŷ)² + Σ_m [γT_m + (1/2)λ||w_m||²]
```

where `T_m` = number of leaves, `w_m` = leaf weights, `η` = learning rate.

### 2.2 MLP (Multi-Layer Perceptron)

```
h₁ = ReLU(W₁·x + b₁)      [Input → 256]
h₂ = ReLU(W₂·h₁ + b₂)     [256 → 128]
h₃ = ReLU(W₃·h₂ + b₃)     [128 → 64]
ŷ  = W₄·h₃ + b₄            [64 → 1]
```

With BatchNorm, Dropout(p=0.2), Adam optimizer, and early stopping.

---

## 3. Chaos Engineering Framework

### 3.1 Chaos Monkey (Random Local Failures)

| Perturbation | Formula | Interpretation |
|-------------|---------|----------------|
| Missing Data | `M ~ Bernoulli(1-p), y' = M⊙y` | Sensor/data pipeline failures |
| Noise Injection | `x' = x + ε, ε ~ N(0, σ²)` | Measurement noise, sensor drift |
| Feature Dropout | `x'_j = x_j · B_j, B_j ~ Bernoulli(1-p)` | Feature extraction failures |
| Batch Corruption | `y' = y + N(0, 2σ_y)` for random fraction | Data pipeline corruption |

### 3.2 Chaos Kong (Large-Scale Failures)

| Perturbation | Formula | Interpretation |
|-------------|---------|----------------|
| Store Removal | Remove all data for k stores | Store shutdown, regional disaster |
| Temporal Outage | `y'_{i,t} = 0 ∀ t ∈ [t₀, t₀+Δ]` | System outage, complete demand collapse |
| Demand Spike | `y' = α·y, α >> 1` for subset | Panic buying, viral demand |

### 3.3 Distribution Shift Interpretation

All chaos perturbations model distribution shift:
```
P_train(X, Y) ≠ P_test(X, Y)
```

Chaos Monkey creates **mild** shifts (local noise), while Chaos Kong creates **severe** shifts (structural changes).

---

## 4. Evaluation Metrics

### 4.1 WRMSSE (Weighted Root Mean Squared Scaled Error)

For each series `i`:
```
RMSSE_i = sqrt( (1/h) Σ_{t=n+1}^{n+h} (y_t - ŷ_t)² / (1/(n-1)) Σ_{t=2}^{n} (y_t - y_{t-1})² )
```

Weights based on dollar sales:
```
w_i = Σ (sales × price) / Σ_all (sales × price)
```

Final: `WRMSSE = (1/12) Σ_{l=1}^{12} Σ_{i ∈ level_l} w_{i,l} · RMSSE_{i,l}`

### 4.2 Robustness Metric

```
R(p) = Metric_baseline / Metric_chaos
```

- `R = 1.0`: No degradation
- `R < 1.0`: Performance degradation (lower = worse)
- `R > 1.0`: Impossible for well-calibrated baseline (would indicate chaos improved performance)

### 4.3 Other Metrics

- **RMSE** = `sqrt((1/n) Σ(y - ŷ)²)`
- **MAE** = `(1/n) Σ|y - ŷ|`

---

## 5. Setup & Usage

### Installation

```bash
cd m5_chaos_forecasting
pip install -r requirements.txt
```

### M5 Dataset

Place the M5 Forecasting dataset files in:
```
C:\Users\cynic\Downloads\m5-forecasting-accuracy\
├── calendar.csv
├── sales_train_validation.csv
├── sales_train_evaluation.csv
├── sell_prices.csv
└── sample_submission.csv
```

### Running

```bash
# Full pipeline (recommended first run)
python main.py --mode all --sample 500

# Full dataset (takes longer)
python main.py --mode all

# Individual stages
python main.py --mode preprocess
python main.py --mode train --model lgbm mlp
python main.py --mode experiment --failures missing_data noise_injection
python main.py --mode analyze
```

---

## 6. Project Structure

```
m5_chaos_forecasting/
├── main.py                          # CLI entry point
├── config.py                        # Central configuration
├── requirements.txt                 # Dependencies
├── src/
│   ├── data_loader.py               # M5 data loading
│   ├── feature_engineering.py       # Feature construction
│   ├── models/
│   │   ├── lightgbm_model.py        # LightGBM forecaster
│   │   └── mlp_model.py             # MLP forecaster
│   ├── chaos/
│   │   ├── chaos_monkey.py          # Random failures
│   │   ├── chaos_kong.py            # Large-scale failures
│   │   └── fault_injection.py       # Systematic experiments
│   ├── metrics/
│   │   └── wrmsse.py                # WRMSSE + RMSE + MAE
│   └── pipeline/
│       ├── experiment_runner.py      # Orchestration
│       └── results_store.py         # Results storage
├── analysis/
│   ├── analyze_results.py           # Visualization + insights
│   └── plots/                       # Generated figures
└── experiments/
    └── results/                     # CSV logs
```

---

## 7. Experiment Design

Each experiment is defined as:
```
E_k = (model, failure_type, intensity, seed)
```

With multiple seeds for statistical significance, creating a full factorial design
across chaos types and intensities.

---

## 8. License

Research project — for academic use.
