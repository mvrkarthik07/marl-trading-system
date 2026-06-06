# MARL Stock Trading System

A multi-agent reinforcement learning trading framework that combines **MADDPG agents**, strategy-aware stock selection, dynamic meta-allocation, validation-based fallback logic, and benchmark-aware portfolio evaluation.

The project explores whether multiple specialised agents can manage a stock portfolio across changing market regimes while improving risk-adjusted performance against a buy-and-hold benchmark.

---

## Project Overview

This system trains multiple agents with different portfolio roles:

| Agent | Role | Purpose |
|---|---|---|
| Agent 0 | Momentum | Captures stocks with strong trend and price continuation |
| Agent 1 | Contrarian | Identifies oversold or rebound candidates |
| Agent 2 | Market Maker / Risk Control | Reduces volatility and manages defensive exposure |

Each agent operates on a role-specific stock universe. The final portfolio is built through a meta-allocation layer that combines the agent portfolios and evaluates them against a benchmark.

The framework includes:

- Multi-agent actor-critic training
- Strategy-aware stock universe selection
- Analyst-prior and RL alpha blending
- Walk-forward validation and testing
- Random seed robustness checks
- Validation kill switch
- Dynamic fallback logic
- Benchmark-relative evaluation
- Drawdown and Sharpe-based diagnostics

---

## Why This Project Exists

Most simple machine learning trading projects report one lucky backtest. This project focuses on a harder problem:

> Can a multi-agent system adapt across different market periods while controlling downside risk?

The system is evaluated not only on raw return, but also on:

- Out-of-sample return
- Sharpe ratio
- Maximum drawdown
- Benchmark-relative performance
- Stability across random seeds
- Behaviour across different market regimes

---

## Data

The project uses historical US large-cap equity data downloaded through `yfinance`.

The dataset includes engineered OHLCV and technical indicators such as:

- Open, High, Low, Close, Volume
- Daily returns
- Rolling volatility
- RSI
- Bollinger Band position
- SMA-based trend indicators
- Dollar volume / liquidity features

The engineered dataset is cached locally as:

`results/ohlcv_features_largecap.parquet`

---

## Walk-Forward Setup

The system uses walk-forward testing to reduce train-test leakage.

| Period | Training Window | Validation Window | Test Window |
|---|---|---|---|
| Period 1 | Pre-2022 | 2022 | 2023 |
| Period 2 | Pre-2023 | 2023 | 2024 |

The validation period is used to select alpha, fallback behaviour, and allocation logic. The test period is only used after those choices are locked.

---

## Most Recent Strong Result: Period 2

The most recent dynamic rolling run produced strong results in **Period 2**, where the deployed model outperformed the benchmark on return, Sharpe ratio, and drawdown.

| Metric | Model | Benchmark |
|---|---:|---:|
| Return | 25.45% | 16.75% |
| Sharpe Ratio | 1.789 | 1.345 |
| Max Drawdown | -6.01% | -7.62% |

The deployed portfolio used an analyst fallback dynamic policy with a rolling benchmark sleeve.

**Out-of-sample test evaluation**

- Alpha: `1.00`
- Mode: `ANALYST_FALLBACK_DYNAMIC`
- Strategy Return: `27.28%`
- Strategy Sharpe: `1.902`
- Average Benchmark Sleeve: `0.14`
- Final Return: `25.45%`
- Final Sharpe: `1.789`
- Final Max Drawdown: `-6.01%`

---

## Period 2 Performance Charts

### Period 2 Return vs Benchmark

![Period 2 Return vs Benchmark](results/final_readme_run_v3/readme_charts/period2_return_vs_benchmark.png)

### Period 2 Sharpe Ratio vs Benchmark

![Period 2 Sharpe Ratio vs Benchmark](results/final_readme_run_v3/readme_charts/period2_sharpe_vs_benchmark.png)

### Period 2 Max Drawdown vs Benchmark

![Period 2 Max Drawdown vs Benchmark](results/final_readme_run_v3/readme_charts/period2_drawdown_vs_benchmark.png)

### Period 2 Equity Curve and Drawdown

![Period 2 Equity Curve and Drawdown](results/final_readme_run_v3/readme_charts/period2_equity_drawdown.png)

---

## Walk-Forward Aggregate Results

The broader walk-forward results show that the system performs strongly in some regimes, especially Period 2, but still has regime sensitivity in upside capture.

| Period | Seed | Mode | Model Return | Benchmark Return | Model Sharpe | Benchmark Sharpe | Model Max DD | Benchmark Max DD |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | 42 | MADDPG_DYNAMIC | 10.95% | 26.01% | 1.758 | 1.703 | -5.09% | -12.66% |
| 1 | 1337 | MADDPG_DYNAMIC | 6.18% | 26.01% | 0.652 | 1.703 | -9.64% | -12.66% |
| 1 | 2026 | MADDPG_DYNAMIC | 11.33% | 26.01% | 1.168 | 1.703 | -8.54% | -12.66% |
| 2 | 42 | ANALYST_FALLBACK_DYNAMIC | 25.45% | 16.75% | 1.789 | 1.345 | -6.01% | -7.62% |
| 2 | 1337 | ANALYST_FALLBACK_DYNAMIC | 25.45% | 16.75% | 1.789 | 1.345 | -6.01% | -7.62% |
| 2 | 2026 | ANALYST_FALLBACK_DYNAMIC | 25.45% | 16.75% | 1.789 | 1.345 | -6.01% | -7.62% |

### Aggregate Summary

| Metric | Model | Benchmark |
|---|---:|---:|
| Average Return | 17.47% | 21.38% |
| Average Sharpe Ratio | 1.491 | 1.524 |
| Average Max Drawdown | -6.88% | -10.14% |

The system’s strongest aggregate behaviour is downside control. It reduced average maximum drawdown from **-10.14%** to **-6.88%**. However, Period 1 shows that the model still undercaptures sharp rebound markets.

---

## Walk-Forward Charts

### Return by Period and Seed

![Return by Period and Seed](results/absolute_final_run/readme_charts/return_by_period_seed.png)

### Sharpe Ratio by Period and Seed

![Sharpe Ratio by Period and Seed](results/absolute_final_run/readme_charts/sharpe_by_period_seed.png)

### Max Drawdown by Period and Seed

![Max Drawdown by Period and Seed](results/absolute_final_run/readme_charts/drawdown_by_period_seed.png)

### Excess Return by Period and Seed

![Excess Return by Period and Seed](results/absolute_final_run/readme_charts/excess_return_by_period_seed.png)

---

## Architecture

The system follows this pipeline:

1. Historical OHLCV data
2. Feature engineering
3. Strategy analyst
4. Role-specific stock universes
5. MADDPG agent training
6. Checkpoint alpha sweep
7. Validation gate / kill switch
8. Dynamic meta-allocation
9. Out-of-sample test evaluation
10. Diagnostics and reporting

### Core Components

| File / Module | Purpose |
|---|---|
| `train_maddpg.py` | Main experiment runner |
| `agents/maddpg_agent.py` | MADDPG actors, critics, replay buffer, and training loop |
| `envs/continuous_trading_env.py` | Trading environment with continuous portfolio-weight actions |
| `selection/strategy_analyst.py` | Strategy-aware stock scoring and universe selection |
| `selection/universe.py` | Large-cap US stock universe |
| `data/fetch_data.py` | Data download and feature engineering |
| `portfolio/meta_allocator.py` | Meta-allocation across agents |
| `utils/metrics.py` | Return, Sharpe, drawdown, Calmar, and win-rate metrics |

---

## Training Command

A typical full walk-forward robustness run:

`python -u train_maddpg.py --exp-name final_readme_run --timesteps 30000 --checkpoint-sweep --eval-interval 2500 --walk-forward --seeds 42,1337,2026 2>&1 | tee final_readme_run.log`

---

## Key Design Decisions

### 1. Validation Chooses, Test Only Reports

The test set is not used for model selection. Alpha selection, fallback decisions, and allocation choices are made using validation data.

### 2. Multiple Random Seeds

The model is evaluated across multiple seeds to avoid presenting a single lucky run.

### 3. Walk-Forward Testing

Instead of relying on one static train-test split, the system is tested across multiple time regimes.

### 4. Dynamic Fallback

If the trained policy underperforms during validation, the system can fall back to a more stable analyst-prior strategy.

### 5. Benchmark-Aware Evaluation

Every result is compared against an equal-weight buy-and-hold benchmark over the same stock universe.

---

## Interpretation

The current system is best understood as a **risk-controlled dynamic allocation framework**, not a fully solved benchmark-beating trading engine.

The strongest observed behaviours are:

- Better drawdown control
- Strong Period 2 out-of-sample performance
- Effective fallback behaviour when RL policy is weak
- Robustness improvements from dynamic allocation

The main limitation is weaker upside capture during sharp rebound markets, especially Period 1.

In short, the framework shows promise as a defensive and regime-aware allocation system, but further work is needed to improve bull-market participation.

---

## Limitations

This project is for research and educational purposes only. It is not financial advice and should not be used for live trading without further validation.

Known limitations:

- Transaction costs and slippage are simplified
- Benchmark sleeve logic is still experimental
- The system can underperform in sharp rebound markets
- Some runs show seed sensitivity
- Results depend on historical market regimes
- No live execution or broker integration is included

---

## Future Improvements

Planned improvements include:

- Stronger market regime detection
- Better benchmark-sleeve control during rebound markets
- PPO or SAC comparison against MADDPG
- Sector-neutral benchmark construction
- More realistic transaction cost modelling
- Expanded walk-forward periods
- Saved daily equity curves for every run
- Public dashboard for result inspection

---

## Disclaimer

This project is a research prototype. It is not intended for production trading or investment decision-making. Past performance does not imply future performance.
