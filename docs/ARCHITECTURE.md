# CRT Quant Agent v2 — System Architecture

## Overview

A self-improving, anti-curve-fit quantitative trading agent built around
Candle Range Theory (CRT). The system combines rule-based signal generation,
machine learning, reinforcement learning, AI reasoning, and genetic evolution
to continuously adapt to changing market conditions.

---

## Module Map

```
crt_system/
├── config/          Settings, secrets, validation
├── data/            Multi-exchange OHLCV fetcher + Parquet cache
├── features/        Feature engineering (29 features per bar)
├── regime/          Market regime detection (TRENDING/RANGING/COMPRESSION/EXPANSION)
├── strategies/      CRT strategy with adaptive thresholds
├── ml/              XGBoost/RandomForest win-probability filter
├── ai/              Claude meta-reasoning layer
├── risk/            Kelly sizing, circuit breakers, daily limits
├── portfolio/       Correlation management, volatility targeting
├── execution/       ccxt order engine with retry + fill confirmation
├── journal/         SQLite trade journal with full metadata
├── evaluation/      Performance metrics (Sharpe, Sortino, Ulcer, EV, etc.)
├── backtesting/     Event-driven backtester + walk-forward + Monte Carlo
├── evolution/       Genetic algorithm parameter search
├── learning/        Self-improvement loop + RL agent (PPO)
├── memory/          Vector similarity store for pattern recall
├── monitoring/      Telegram alerts, structured logging, performance targets
├── agent/           Central controller — orchestrates all subsystems
└── main.py          CLI entry point
```

---

## Signal Pipeline (per scan cycle, every 60s)

```
For each symbol × timeframe:

  1. FETCH          ccxt OHLCV → DataCache (Parquet)
  2. FEATURES       FeatureEngine → 29-dim enriched DataFrame
  3. REGIME         RegimeDetector → TRENDING/RANGING/COMPRESSION/EXPANSION
                    + volatility state (HIGH/NORMAL/LOW)
                    + Hurst exponent (persistence vs mean-reversion)
  4. CRT SIGNAL     Adaptive range+sweep detection
                    Score = 0.35×sweep_depth + 0.30×conviction
                          + 0.20×volume + 0.15×regime_align
                    Threshold adapts per regime (tighter in trends)
  5. ML FILTER      XGBoost P(win) — trained on trade history
                    Reject if P(win) < min_p_win (default 0.55)
  6. MEMORY RECALL  Cosine similarity search in PatternMemory
                    Historical WR of similar setups → confidence boost
  7. AI FILTER      Claude evaluates macro context
                    Returns confidence_score (0–1)
                    Reject if confidence < min_confidence (default 0.50)
  8. RISK GATE      Daily loss / drawdown / position count limits
                    Volatility circuit breaker (ATR spike → halt)
                    3 consecutive losses → pause for review
  9. PORTFOLIO GATE Correlation check (reject if corr > 0.7 with open pos)
                    Volatility targeting (scale to 15% annualised vol)
                    Max asset exposure cap (40%)
 10. SIZE           Fractional Kelly × vol scalar × regime scalar
 11. EXECUTE        ccxt limit order → fill confirmation → SL/TP placement
 12. JOURNAL        Full trade metadata logged to SQLite
 13. MEMORY STORE   Feature vector stored for future recall
```

---

## Self-Improvement Loop

Triggers after every N closed trades (default: 50).

```
1. Pull labelled trade history from journal
2. Compute performance metrics (EV, Sharpe, WR, PF, Ulcer)
3. Retrain ML model on all historical data
4. Update RL agent (PPO) on trade episodes
5. Analyse winning vs losing patterns by:
   - Regime (which regimes produce most wins?)
   - Timeframe (which TF is most reliable?)
   - CRT score (does higher score predict wins?)
   - ML confidence (is ML actually predictive?)
6. Adaptive threshold adjustment:
   - EV < -0.05  → tighten CRT min_score (+0.03) and ML min_p_win (+0.02)
   - EV > +0.10 AND WR > 55% → relax thresholds slightly
   - Bounded: CRT [0.38, 0.80], ML [0.45, 0.70]
7. Save insight report to learning/insights/
```

**A new parameter set is ONLY deployed if:**
- Walk-forward passes ≥ 75% of rolling windows
- Monte Carlo P(profit) ≥ 75% across 1,000 randomised runs
- Parameter stability check: ±1 step perturbations don't destroy EV

---

## Anti-Curve-Fitting System

### Walk-Forward Analysis
```
Data split: [====TRAIN (60%)====][==VAL (20%)==][=TEST (20%)=]
Rolled across 5 windows. Must pass ≥ 75%.
Overfitting detection: train_WR - test_WR > 15% → FAIL
```

### Monte Carlo Simulation
```
1,000 runs of:
  - Randomised trade order (sequence independence)
  - Random slippage ±0.05R per trade (latency model)
  - Bootstrap resampling with replacement

Pass criteria:
  - P(positive EV) ≥ 75%
  - 5th percentile EV > -0.02R
  - 5th percentile Sharpe > 0
```

### Parameter Stability Analysis
```
For each evolved parameter, apply ±1 step perturbation.
If EV drops by > stability_delta (0.10), strategy is UNSTABLE.
Unstable strategies get fitness penalty × 0.7 in evolution.
```

### Genetic Evolution (Anti-Overfit Version)
```
Population: 30 individuals
Generations: 15
Fitness evaluated ONLY on test set (never training data)
Stability check built into fitness function
Minimum 30 trades required to qualify
```

---

## Market Regime Detection

| Regime       | Conditions                                          | CRT? | Size |
|--------------|-----------------------------------------------------|------|------|
| TRENDING     | ADX>25, EMA aligned, Hurst>0.52, slope>threshold   | ✓    | 1.0× |
| RANGING      | ADX<20, ATR ratio 0.6–1.5                           | ✓    | 1.0× |
| COMPRESSION  | ATR ratio < 0.6 (coiling)                           | ✗    | 0.0× |
| EXPANSION    | ATR ratio > 1.8 (breakout)                          | ✓    | 0.6× |

Volatility overlay (independent):
- HIGH_VOL  → size × 0.7
- NORMAL_VOL → size × 1.0
- LOW_VOL   → size × 1.1

---

## Risk Management

### Position Sizing
```
Kelly fraction = (p_win × RR − p_loss) / RR
                 where RR = TP2 target = 2.5R

risk_pct = Kelly × fraction (0.5) × vol_scalar × regime_scalar
         = bounded to [0.3%, 2.5%] of equity

size = (equity × risk_pct) / (entry − SL)
```

### Circuit Breakers
| Trigger                          | Action           |
|----------------------------------|------------------|
| Daily loss ≥ 4%                  | HALT trading     |
| Peak drawdown ≥ 10%              | HALT trading     |
| 3 consecutive losses             | PAUSE (manual)   |
| ATR > 3× average (vol spike)     | SKIP symbol      |
| API failures ≥ 10                | HALT execution   |
| Sharpe (live) < 0.3              | Reduce risk 50%  |
| Monthly return < -5%             | PAUSE trading    |

---

## Reinforcement Learning Agent

**Role:** Trade management (not signal generation)

**Learns:** When to hold vs take profit vs cut loss early

**Observations:** [pnl_r, drawdown, time_in_trade, rsi, vol_ratio,
                   regime, atr_ratio, ema_trend, crt_score, ml_p_win,
                   ai_confidence, volatility]

**Reward:**
```
r = pnl_r − (dd_penalty × drawdown) − (vol_penalty × volatility)
```

**Actions:**
- 0 = Hold
- 1 = Close (take profit now)
- 2 = Close (cut loss now)

---

## Performance Metrics

| Metric          | Formula / Description                              |
|-----------------|----------------------------------------------------|
| Expectancy (EV) | (WR × AvgWin) − (LR × AvgLoss)                   |
| Sharpe          | (mean_ret / std_ret) × √252                       |
| Sortino         | (mean_ret / downside_std) × √252                  |
| Calmar          | Total return / max_drawdown                       |
| Ulcer Index     | RMS of percentage drawdowns (lower = smoother)   |
| Profit Factor   | Gross profit / gross loss                         |
| Stability       | Fraction of 5 equal sub-periods with EV > 0      |

**Deployment criteria (all must pass):**
- n_trades ≥ 30
- EV ≥ 0.02R
- Sharpe ≥ 0.5
- Profit Factor ≥ 1.1

---

## Telegram Commands

| Command              | Description                               |
|----------------------|-------------------------------------------|
| `/help`              | Show all commands                         |
| `/status`            | Equity, positions, drawdown, risk         |
| `/close SYM`         | Market-close a position                   |
| `/entry SYM PRICE`   | Execute pending CRT alert at your price   |
| `/crt_pending`       | List pending CRT alerts                   |
| `/crt_cancel SYM`    | Cancel a pending CRT alert                |
| `/pause`             | Stop scanning                             |
| `/resume`            | Resume scanning                           |
| `/recalibrate`       | Force self-improvement cycle              |
