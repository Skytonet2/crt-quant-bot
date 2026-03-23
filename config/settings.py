"""
config/settings.py
Complete type-safe configuration for the CRT Quant System.
All parameters load from config.json, then overlaid from .env secrets.
"""
from __future__ import annotations
import json, os
from pathlib import Path
from typing import Dict, List, Optional
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings


class ExchangeConfig(BaseModel):
    name:            str   = "hyperliquid"
    testnet:         bool  = True
    api_key:         str   = ""
    api_secret:      str   = ""
    private_key:     str   = ""
    account_address: str   = ""
    leverage:        int   = 10
    order_type:      str   = "limit"   # limit | market
    slippage_tol:    float = 0.005     # reject if slippage > 0.5%
    max_retries:     int   = 3
    retry_delay:     float = 1.5


class DataConfig(BaseModel):
    symbols:         List[str]  = ["BTC/USDT", "ETH/USDT", "SOL/USDT"]
    timeframes:      List[str]  = ["15m", "1h", "4h", "1d"]
    primary_tf:      str        = "1h"
    htf:             str        = "4h"
    ltf:             str        = "15m"
    lookback:        int        = 500
    cache_dir:       str        = "data/cache"
    cache_ttl_min:   int        = 30


class FeatureConfig(BaseModel):
    rsi_period:      int   = 14
    atr_period:      int   = 14
    ema_fast:        int   = 20
    ema_slow:        int   = 50
    ema_trend:       int   = 200
    vwap_period:     int   = 20
    vol_window:      int   = 20
    adx_period:      int   = 14
    bb_period:       int   = 20
    bb_std:          float = 2.0
    returns_lags:    List[int] = [1, 3, 5, 10, 20]


class RegimeConfig(BaseModel):
    adx_trending:    float = 25.0
    adx_ranging:     float = 20.0
    atr_expand_mult: float = 1.5
    atr_compress_mult: float = 0.6
    vol_high_pct:    float = 75.0   # percentile
    vol_low_pct:     float = 25.0
    slope_thresh:    float = 0.0002
    hurst_window:    int   = 100    # Hurst exponent window


class CRTConfig(BaseModel):
    # Range candle detection
    body_ratio:         float = 0.45
    body_ratio_trend:   float = 0.40
    body_ratio_range:   float = 0.50
    # Sweep detection
    min_sweep_atr:      float = 0.10
    # Scoring weights (must sum to 1.0)
    w_sweep_depth:      float = 0.30
    w_conviction:       float = 0.25
    w_volume:           float = 0.15
    w_regime:           float = 0.15
    w_displacement:     float = 0.15
    # Displacement
    min_displacement_atr: float = 0.3
    # Thresholds
    min_score:          float = 0.60
    min_score_adapt:    bool  = True
    cooldown_bars:      int   = 3
    # Entry confirmation
    require_confirmation: bool = True
    confirmation_type:    str  = "bos"   # "bos" | "engulf" | "any"
    # Session limit
    max_trades_per_session: int = 1      # per symbol per UTC day
    # Regime
    allow_expansion:    bool  = False
    # Timeframes to scan
    scan_tfs:           List[str] = ["1h", "4h", "1d"]
    # LTF confirmation
    ltf_confirmation:   bool  = True
    ltf_min_score:      float = 0.50   # lower bar than HTF
    ltf_timeout_bars:   int   = 4      # HTF bars to wait for LTF confirm
    ltf_map:            Dict[str, str] = {"1h": "15m", "4h": "1h", "1d": "4h"}


class OBFVGConfig(BaseModel):
    enabled:              bool  = True
    scan_tfs:             List[str] = ["1h", "4h", "1d"]
    # Order Block detection
    ob_displacement_atr:  float = 1.5    # min move away from OB (ATR multiples)
    ob_max_age_bars:      int   = 50     # OB expires after N bars
    ob_max_active:        int   = 5      # max tracked OBs per sym:tf
    # Fair Value Gap detection
    fvg_min_gap_atr:      float = 0.3    # min FVG width in ATR
    fvg_fill_pct:         float = 0.5    # enter at 50% fill level
    fvg_max_age_bars:     int   = 30
    # Scoring weights (sum=1.0)
    w_ob_strength:        float = 0.25
    w_fvg_width:          float = 0.20
    w_confluence:         float = 0.20
    w_volume:             float = 0.15
    w_regime:             float = 0.10
    w_htf_bias:           float = 0.10
    # Thresholds
    min_score:            float = 0.55
    confluence_bonus:     float = 0.15
    cooldown_bars:        int   = 3
    max_trades_per_session: int = 1
    # LTF confirmation
    ltf_confirmation:     bool  = True
    ltf_map:              Dict[str, str] = {"1h": "15m", "4h": "1h", "1d": "4h"}


class MLConfig(BaseModel):
    model_type:         str   = "xgboost"
    model_path:         str   = "ml/models/predictor.joblib"
    min_samples:        int   = 200
    min_p_win:          float = 0.55
    retrain_every:      int   = 50
    top_n_features:     int   = 20
    # XGBoost
    xgb_n:              int   = 300
    xgb_depth:          int   = 5
    xgb_lr:             float = 0.05
    xgb_subsample:      float = 0.8
    xgb_colsample:      float = 0.8
    # RandomForest fallback
    rf_n:               int   = 200
    rf_depth:           int   = 6
    rf_min_leaf:        int   = 10
    cv_folds:           int   = 5
    test_size:          float = 0.20


class AIConfig(BaseModel):
    enabled:            bool  = True
    model:              str   = "claude-sonnet-4-20250514"
    max_tokens:         int   = 512
    min_confidence:     float = 0.50
    timeout:            int   = 10
    fail_open:          bool  = True


class RiskConfig(BaseModel):
    max_risk_per_trade: float = 0.01   # 1% equity per trade
    max_daily_loss:     float = 0.04   # 4%
    max_drawdown:       float = 0.10   # 10%
    max_positions:      int   = 3
    kelly_fraction:     float = 0.5
    kelly_max:          float = 0.025
    kelly_min:          float = 0.003
    atr_sl_mult:        float = 1.5
    sl_buffer_atr:      float = 0.15    # small buffer beyond sweep extreme
    tp1_r:              float = 1.0
    tp2_r:              float = 2.0
    tp3_r:              float = 3.0
    tp1_pct:            float = 0.50
    tp2_pct:            float = 0.30
    time_stop_bars:     int   = 10      # bars (at 1h) before time-based exit
    # Circuit breakers
    pause_on_3_losses:  bool  = True
    max_vol_spike:      float = 3.0   # ATR multiples above avg → pause
    api_outage_secs:    int   = 60    # retry window before halt


class PortfolioConfig(BaseModel):
    vol_target:         float = 0.15   # 15% annualised vol target
    max_corr:           float = 0.70   # reject if corr > 0.7
    max_asset_exposure: float = 0.40   # max 40% to single asset
    rebalance_hours:    int   = 24


class JournalConfig(BaseModel):
    db_path:            str  = "journal/trades.db"
    csv_path:           str  = "journal/trades.csv"


class BacktestConfig(BaseModel):
    initial_capital:    float = 10_000.0
    commission:         float = 0.0005   # 0.05%
    slippage:           float = 0.001    # 0.1%
    # Walk-forward
    wf_train_pct:       float = 0.60
    wf_val_pct:         float = 0.20
    wf_test_pct:        float = 0.20
    wf_windows:         int   = 5
    # Monte Carlo
    mc_runs:            int   = 1000
    mc_confidence:      float = 0.95
    # Minimum to deploy
    min_trades:         int   = 30
    min_ev:             float = 0.02
    min_sharpe:         float = 0.5
    candles_history:    int   = 50000


class EvolutionConfig(BaseModel):
    population:         int   = 30
    generations:        int   = 15
    mutation_rate:      float = 0.15
    elite_pct:          float = 0.20
    tournament_k:       int   = 4
    min_trades:         int   = 30
    stability_delta:    float = 0.10   # max param change for stability test


class RLConfig(BaseModel):
    algorithm:          str   = "PPO"
    total_timesteps:    int   = 500_000
    n_envs:             int   = 4
    learning_rate:      float = 3e-4
    n_steps:            int   = 2048
    gamma:              float = 0.99
    dd_penalty:         float = 2.0    # drawdown penalty multiplier
    vol_penalty:        float = 0.5
    model_path:         str   = "learning/rl_model"


class SkillConfig(BaseModel):
    enabled:            bool  = True
    db_path:            str   = "skills/skills.db"
    max_skills:         int   = 50


class MemoryConfig(BaseModel):
    db_path:            str   = "memory/patterns.db"
    dim:                int   = 32
    max_patterns:       int   = 5_000
    sim_threshold:      float = 0.85
    top_k:              int   = 5


class MonitoringConfig(BaseModel):
    log_dir:            str   = "logs"
    log_level:          str   = "INFO"
    telegram_enabled:   bool  = True
    telegram_token:     str   = ""
    telegram_chat_id:   str   = ""
    alert_on_entry:     bool  = True
    alert_on_exit:      bool  = True
    alert_on_error:     bool  = True
    alert_on_circuit:   bool  = True
    perf_check_hours:   int   = 24
    min_monthly_return: float = -0.05   # -5% → reduce risk
    min_sharpe_live:    float = 0.3


class AgentConfig(BaseModel):
    name:               str   = "CRT-Quant-v2"
    version:            str   = "2.0.0"
    environment:        str   = "paper"   # paper | live
    scan_interval:      int   = 60
    monitor_interval:   int   = 15

    exchange:   ExchangeConfig   = Field(default_factory=ExchangeConfig)
    data:       DataConfig       = Field(default_factory=DataConfig)
    features:   FeatureConfig    = Field(default_factory=FeatureConfig)
    regime:     RegimeConfig     = Field(default_factory=RegimeConfig)
    crt:        CRTConfig        = Field(default_factory=CRTConfig)
    obfvg:      OBFVGConfig      = Field(default_factory=OBFVGConfig)
    ml:         MLConfig         = Field(default_factory=MLConfig)
    ai:         AIConfig         = Field(default_factory=AIConfig)
    risk:       RiskConfig       = Field(default_factory=RiskConfig)
    portfolio:  PortfolioConfig  = Field(default_factory=PortfolioConfig)
    journal:    JournalConfig    = Field(default_factory=JournalConfig)
    backtest:   BacktestConfig   = Field(default_factory=BacktestConfig)
    evolution:  EvolutionConfig  = Field(default_factory=EvolutionConfig)
    rl:         RLConfig         = Field(default_factory=RLConfig)
    skills:     SkillConfig      = Field(default_factory=SkillConfig)
    memory:     MemoryConfig     = Field(default_factory=MemoryConfig)
    monitoring: MonitoringConfig = Field(default_factory=MonitoringConfig)


# ── Secrets overlay from environment ──────────────────────────────────────
_ENV_MAP = {
    ("exchange", "api_key"):         "CRT_API_KEY",
    ("exchange", "api_secret"):      "CRT_API_SECRET",
    ("exchange", "private_key"):     "CRT_PRIVATE_KEY",
    ("exchange", "account_address"): "CRT_ACCOUNT_ADDRESS",
    ("monitoring", "telegram_token"):    "TELEGRAM_TOKEN",
    ("monitoring", "telegram_chat_id"):  "TELEGRAM_CHAT_ID",
    ("ai",         "api_key"):           "ANTHROPIC_API_KEY",
}


def load_config(path: str = "config/config.json") -> AgentConfig:
    from dotenv import load_dotenv
    load_dotenv()
    data: dict = {}
    p = Path(path)
    if p.exists():
        with open(p) as f:
            data = json.load(f)
    for (sec, key), env in _ENV_MAP.items():
        val = os.environ.get(env)
        if val:
            data.setdefault(sec, {})[key] = val
    return AgentConfig(**data)


def save_config(cfg: AgentConfig, path: str = "config/config.json"):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    safe = cfg.model_dump()
    for sec in ("exchange", "monitoring", "ai"):
        for k in ("api_key", "api_secret", "private_key", "token",
                  "telegram_token"):
            safe.get(sec, {}).pop(k, None)
    with open(path, "w") as f:
        json.dump(safe, f, indent=2)
