# CRT Quant Agent v2 — Deployment Guide

---

## 1. Installation

```bash
# Clone / copy project to VPS
cd /root && mkdir crt_quant && cd crt_quant

# Install dependencies
pip install -r requirements.txt --break-system-packages

# Copy config
cp config/config.json config/config.json   # already there
cp .env.example .env
nano .env                                   # fill in secrets
```

---

## 2. Configuration

Edit `.env`:
```env
CRT_PRIVATE_KEY=0x...          # Hyperliquid wallet private key
CRT_ACCOUNT_ADDRESS=0x...      # Wallet address
TELEGRAM_TOKEN=123456:ABC...   # From @BotFather
TELEGRAM_CHAT_ID=123456789     # Your chat ID
ANTHROPIC_API_KEY=sk-ant-...   # Claude API key
```

Edit `config/config.json`:
- Set `"environment": "paper"` to start in paper trading mode
- Set `"environment": "live"` only after thorough testing
- Adjust `symbols`, `scan_interval`, risk limits as needed

---

## 3. Paper Trading (Start Here)

```bash
# Run in terminal — watch output
cd /root/crt_quant
python main.py live

# Or background with logs
nohup python main.py live > logs/live.log 2>&1 &

# Follow logs
tail -f logs/crt_agent.log
```

The bot will send a Telegram startup message within 10 seconds.
Test with `/status` in Telegram.

---

## 4. Validation Workflow (Before Going Live)

### Step 1: Backtest
```bash
python main.py backtest
```
Must see `Deploy: YES` for all symbols.

### Step 2: Walk-Forward
```bash
python main.py walkforward
```
Must see `Verdict: PASS` (≥ 75% windows passing).

### Step 3: Monte Carlo
```bash
python main.py montecarlo
```
Must see `Robust: YES` and `P(profit) ≥ 75%`.

### Step 4: Parameter Evolution (Optional — hours)
```bash
python main.py evolve
```
Optimises CRT parameters on out-of-sample data.
Apply best params to `config/config.json`.

### Step 5: Paper trade for 2–4 weeks
Watch for consistent P(win) matching backtest expectations.

### Step 6: Go Live
Set `"environment": "live"` in config.json.
Start with 1% risk per trade, monitor closely.

---

## 5. systemd Service (Survive Reboots + Auto-Restart)

```bash
cat > /etc/systemd/system/crtquant.service << 'EOF'
[Unit]
Description=CRT Quant Agent
After=network.target

[Service]
Type=simple
WorkingDirectory=/root/crt_quant
ExecStart=/usr/bin/python3 main.py live
Restart=always
RestartSec=10
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
systemctl enable crtquant
systemctl start crtquant
systemctl status crtquant

# View logs
journalctl -u crtquant -f
```

---

## 6. Monitoring

```bash
# Performance report
python main.py report

# Force self-improvement cycle
python main.py retrain

# Live log
tail -f logs/crt_agent.log

# Journal CSV
cat journal/trades.csv
```

---

## 7. Curve-Fit Detection Report

```bash
# Run full validation suite and save report
python main.py walkforward > docs/wf_report.txt
python main.py montecarlo >> docs/wf_report.txt
cat docs/wf_report.txt
```

**Interpret walk-forward output:**
```
Walk-forward: BTC/USDT
  Verdict   : PASS             ← Strategy generalises across time
  Pass rate : 4/5              ← 4 of 5 rolling windows profitable
  Agg EV    : +0.0421R         ← Average edge per trade
  Agg Sharpe: 1.23             ← Risk-adjusted return

  Win 1: ✓ test_EV=+0.051R WR=58.3% n=36
  Win 2: ✓ test_EV=+0.038R WR=55.1% n=41
  Win 3: ✗ test_EV=-0.012R ...       ← One bad period is ok
  Win 4: ✓ test_EV=+0.044R WR=57.2% n=39
  Win 5: ✓ test_EV=+0.039R WR=56.8% n=37
```

**Red flags (do NOT go live):**
- Verdict: FAIL (< 75% windows passing)
- Large train WR vs test WR gap (> 15%): indicates curve-fitting
- MC P(profit) < 75%: strategy not robust to random variation
- EV_5pct < -0.02R: unacceptable worst-case tail

---

## 8. How the Agent Improves Over Time

```
Week 1-2:  Paper trading, 0 ML training data
           Bot uses base prior (50% win rate assumption)
           CRT signals at default thresholds

Week 3-4:  50+ trades close
           First ML retrain triggers
           XGBoost trained on real outcomes
           Thresholds auto-adjust based on EV

Month 2+:  200+ trades
           ML model becomes statistically meaningful
           RL agent trains on trade episodes
           Pattern memory has 100+ recalled setups
           Evolution run to find better parameters

Month 6+:  Highly personalised to the symbols/TFs you trade
           Self-regulating: tightens in losing streaks,
           relaxes in winning ones
```

---

## 9. Emergency Procedures

### Bot not responding to Telegram:
```bash
# Run diagnostics
python tg_diag.py   # if present from crt_bot_v5

# Or check service
systemctl status crtquant
journalctl -u crtquant --since "5 minutes ago"
```

### Force-stop all trading:
```bash
# Telegram
/pause

# Or kill process
systemctl stop crtquant
```

### Reset circuit breaker (after manual review):
```python
from config.settings import load_config
from risk.manager import RiskManager
cfg = load_config()
rm  = RiskManager(cfg)
rm.resume()
```

### Clear ML model and retrain from scratch:
```bash
rm ml/models/predictor.joblib
python main.py retrain
```

---

## 10. File Structure After Running

```
crt_quant/
├── config/
│   ├── config.json          ← Main config
│   └── settings.py
├── data/
│   └── cache/               ← Parquet OHLCV cache
├── journal/
│   ├── trades.db            ← SQLite trade journal
│   └── trades.csv           ← CSV backup (exported on report)
├── ml/
│   └── models/
│       └── predictor.joblib ← Trained ML model
├── memory/
│   └── patterns.db          ← Vector pattern store
├── learning/
│   ├── rl_model.zip         ← Trained RL agent
│   └── insights/            ← Self-improvement reports (JSON)
│       ├── insight_1710000000.json
│       └── ...
├── logs/
│   └── crt_agent.log        ← Structured logs
└── .env                     ← Secrets (never commit)
```
