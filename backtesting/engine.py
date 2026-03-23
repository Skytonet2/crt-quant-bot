"""
backtesting/engine.py
─────────────────────────────────────────────────────────────────────────────
Event-driven backtesting engine.

Features:
  - Zero lookahead (features computed only on history up to bar i)
  - Realistic commission + slippage simulation
  - Order book impact model (size-based)
  - Multi-TP partial close simulation
  - Full performance metrics output
"""
from __future__ import annotations
import logging, uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config.settings import AgentConfig
from evaluation.metrics import PerformanceEvaluator
from features.engine import FeatureEngine
from strategies.crt import CRTStrategy, Signal, SignalType
from regime.detector import RegimeDetector

log = logging.getLogger("backtesting.engine")


@dataclass
class BTPos:
    id:        str
    direction: SignalType
    entry:     float
    size:      float
    sl:        float
    tp1:       float
    tp2:       float
    tp3:       float
    bar:       int
    tf:        str  = "1h"
    tp1_hit:   bool = False
    tp2_hit:   bool = False
    score:     float = 0.0
    regime:    str   = ""
    features:  dict  = field(default_factory=dict)
    reason:    str   = ""

    def is_long(self) -> bool: return self.direction == SignalType.LONG

    def pnl_r(self, px: float) -> float:
        risk = abs(self.entry - self.sl)
        if risk <= 0: return 0.0
        return ((px - self.entry) if self.is_long() else (self.entry - px)) / risk


@dataclass
class BTTrade:
    id:          str
    symbol:      str
    direction:   str
    entry:       float
    exit_px:     float
    size:        float
    pnl_usd:     float
    pnl_r:       float
    entry_bar:   int
    exit_bar:    int
    reason:      str
    strategy:    str   = "CRT"
    timeframe:   str   = ""
    sl:          float = 0.0
    tp1:         float = 0.0
    tp2:         float = 0.0
    tp3:         float = 0.0
    score:       float = 0.0
    regime:      str   = ""
    features:    dict  = field(default_factory=dict)

    @property
    def profitable(self) -> int: return int(self.pnl_usd > 0)

    @property
    def duration_bars(self) -> int: return self.exit_bar - self.entry_bar


class BacktestEngine:
    def __init__(self, cfg: AgentConfig):
        self.cfg     = cfg
        self.bc      = cfg.backtest
        self.feat_eng = FeatureEngine(cfg)
        self.regime   = RegimeDetector(cfg)
        self.evaluator= PerformanceEvaluator(cfg)

    def run(
        self,
        df_raw:    pd.DataFrame,
        strategy:  CRTStrategy,
        symbol:    str,
        tf:        str = "1h",
        capital:   Optional[float] = None,
        ltf_df_raw: Optional[pd.DataFrame] = None,
    ) -> dict:
        cap = capital or self.bc.initial_capital
        log.info(f"Backtest {symbol}/{tf} bars={len(df_raw)} cap=${cap:,.0f}")

        # Full feature computation (no lookahead — features look back only)
        df = self.feat_eng.compute(df_raw)
        if df is None or len(df) < 60:
            return {"metrics": {"status": "insufficient_data"}, "trades": []}

        # LTF data for confirmation (optional)
        ltf_df = None
        ltf_tf = self.cfg.crt.ltf_map.get(tf) if ltf_df_raw is not None else None
        if ltf_df_raw is not None and len(ltf_df_raw) > 60:
            ltf_df = self.feat_eng.compute(ltf_df_raw)

        equity   = cap
        pos: Optional[BTPos] = None
        trades   = []
        eq_curve = [cap]
        warmup   = 60
        session_count: dict = {}  # {"symbol:YYYY-MM-DD": count}

        for i in range(warmup, len(df)):
            bar = df.iloc[i]
            h, l, c = float(bar["high"]), float(bar["low"]), float(bar["close"])

            # ── Manage open position ──────────────────────────────
            if pos is not None:
                closed, trade = self._manage(pos, bar, i, symbol, equity)
                if closed and trade:
                    equity += trade.pnl_usd
                    trades.append(trade)
                    pos = None
                eq_curve.append(equity)
                continue

            # ── Session limit check ─────────────────────────────
            bar_ts = bar.get("time", 0)
            if bar_ts > 0:
                bar_date = pd.Timestamp(bar_ts, unit="ms").strftime("%Y-%m-%d")
            else:
                bar_date = str(i)
            skey = f"{symbol}:{bar_date}"
            if session_count.get(skey, 0) >= self.cfg.crt.max_trades_per_session:
                eq_curve.append(equity)
                continue

            # ── Signal generation (strictly historical) ───────────
            hist = df.iloc[:i+1]
            reg  = self.regime.detect(hist)
            sig  = strategy.generate_signal(hist, symbol, tf, regime=reg)

            if not sig.is_tradeable:
                eq_curve.append(equity)
                continue

            # ── LTF Confirmation (if data available) ────────────
            if ltf_df is not None and ltf_tf and self.cfg.crt.ltf_confirmation:
                ltf_sig = self._check_ltf_bt(sig, ltf_df, bar, strategy, ltf_tf)
                if ltf_sig is None:
                    eq_curve.append(equity)
                    continue
                sig = ltf_sig  # Use LTF-refined entry/SL

            # ── Size + fill ───────────────────────────────────────
            risk   = sig.risk()
            if risk <= 0:
                eq_curve.append(equity)
                continue

            risk_usd  = equity * self.cfg.risk.max_risk_per_trade
            size      = risk_usd / risk
            fill_px   = self._fill_price(sig.entry, sig.direction, size, c)
            equity   -= fill_px * size * self.bc.commission

            pos = BTPos(
                id=str(uuid.uuid4())[:8], direction=sig.signal_type,
                entry=fill_px, size=size,
                sl=sig.sl, tp1=sig.tp1, tp2=sig.tp2, tp3=sig.tp3,
                bar=i, tf=tf,
                score=sig.score, regime=sig.regime,
                features=sig.features, reason=sig.reason,
            )
            session_count[skey] = session_count.get(skey, 0) + 1
            eq_curve.append(equity)

        # Force-close any open position at end
        if pos is not None:
            last = df.iloc[-1]
            px   = float(last["close"])
            pnl_r = pos.pnl_r(px)
            risk  = abs(pos.entry - pos.sl)
            pnl_usd = pnl_r * risk * pos.size - px * pos.size * self.bc.commission
            trades.append(BTTrade(
                id=pos.id, symbol=symbol,
                direction=pos.direction.value,
                entry=pos.entry, exit_px=px,
                size=pos.size, pnl_usd=pnl_usd, pnl_r=pnl_r,
                entry_bar=pos.bar, exit_bar=len(df)-1,
                reason="end_of_data",
                timeframe=pos.tf, sl=pos.sl, tp1=pos.tp1, tp2=pos.tp2, tp3=pos.tp3,
                score=pos.score, regime=pos.regime, features=pos.features,
            ))
            equity += pnl_usd
            eq_curve.append(equity)

        trades_df = pd.DataFrame([{
            "pnl_r":         t.pnl_r,
            "pnl_usd":       t.pnl_usd,
            "profitable":    t.profitable,
            "strategy":      t.strategy,
            "duration_mins": t.duration_bars * self._bar_mins(tf),
        } for t in trades])

        metrics = self.evaluator.compute(trades_df, initial_equity=cap)
        deployable, fails = self.evaluator.is_deployable(metrics)
        metrics["deployable"] = deployable
        metrics["fail_reasons"] = fails

        # Exit reason breakdown
        reason_counts = {}
        for t in trades:
            reason_counts[t.reason] = reason_counts.get(t.reason, 0) + 1
        reason_str = " ".join(f"{k}={v}" for k, v in sorted(reason_counts.items()))

        log.info(
            f"Backtest done: {len(trades)} trades "
            f"EV={metrics.get('expectancy_r',0):+.3f}R "
            f"Sharpe={metrics.get('sharpe',0):.2f} "
            f"Deploy={'YES' if deployable else 'NO'} "
            f"exits=[{reason_str}]"
        )
        return {
            "metrics":      metrics,
            "trades":       trades,
            "equity_curve": np.array(eq_curve),
            "final_equity": equity,
        }

    # ── Position management ────────────────────────────────────────────

    def _manage(
        self, pos: BTPos, bar, idx: int, sym: str, equity: float
    ) -> Tuple[bool, Optional[BTTrade]]:
        h, l = float(bar["high"]), float(bar["low"])
        rc   = self.cfg.risk
        comm = self.bc.commission
        slip = self.bc.slippage

        def close(px, reason):
            exit_px = px * (1 - slip) if pos.is_long() else px * (1 + slip)
            pnl_r   = pos.pnl_r(exit_px)
            pnl_usd = pnl_r * abs(pos.entry-pos.sl)*pos.size - exit_px*pos.size*comm
            return True, BTTrade(
                id=pos.id, symbol=sym, direction=pos.direction.value,
                entry=pos.entry, exit_px=exit_px, size=pos.size,
                pnl_usd=pnl_usd, pnl_r=pnl_r,
                entry_bar=pos.bar, exit_bar=idx, reason=reason,
                timeframe=pos.tf, sl=pos.sl, tp1=pos.tp1, tp2=pos.tp2, tp3=pos.tp3,
                score=pos.score, regime=pos.regime, features=pos.features,
            )

        # Time stop: exit if TP1 not hit within N bars
        if not pos.tp1_hit and rc.time_stop_bars > 0:
            bars_held = idx - pos.bar
            tf_hours  = self._bar_mins(pos.tf) / 60.0
            time_limit = max(3, int(rc.time_stop_bars / max(tf_hours, 0.25)))
            if bars_held >= time_limit:
                return close(float(bar["close"]), "time_stop")

        if pos.is_long():
            if l <= pos.sl:     return close(pos.sl,  "sl")
            if h >= pos.tp3:    return close(pos.tp3, "tp3")
            if not pos.tp1_hit and h >= pos.tp1:
                pos.tp1_hit = True
                pos.size   *= (1 - rc.tp1_pct)
            if pos.tp1_hit and not pos.tp2_hit and h >= pos.tp2:
                pos.tp2_hit = True
                pos.size   *= (1 - rc.tp2_pct)
        else:
            if h >= pos.sl:     return close(pos.sl,  "sl")
            if l <= pos.tp3:    return close(pos.tp3, "tp3")
            if not pos.tp1_hit and l <= pos.tp1:
                pos.tp1_hit = True
                pos.size   *= (1 - rc.tp1_pct)
            if pos.tp1_hit and not pos.tp2_hit and l <= pos.tp2:
                pos.tp2_hit = True
                pos.size   *= (1 - rc.tp2_pct)

        return False, None

    def _check_ltf_bt(
        self, htf_signal: Signal, ltf_df: pd.DataFrame,
        htf_bar, strategy: CRTStrategy, ltf_tf: str,
    ):
        """Check LTF confirmation for an HTF signal in backtest.
        Returns merged signal or None."""
        htf_time = htf_bar.get("time", 0)
        if htf_time <= 0:
            return None

        # Get LTF bars at or before this HTF bar (zero lookahead)
        mask = ltf_df["time"] <= htf_time
        ltf_slice = ltf_df.loc[mask]
        if len(ltf_slice) < 10:
            return None

        # Take recent slice (last ~20 LTF bars covers 1-2 HTF bars)
        ltf_slice = ltf_slice.iloc[-20:]

        ltf_regime = self.regime.detect(ltf_slice)
        return strategy.generate_ltf_confirmation(
            ltf_slice, htf_signal, ltf_tf, regime=ltf_regime)

    def _fill_price(self, entry: float, direction: int, size: float, mid: float) -> float:
        """Simulate market impact: larger size = worse fill."""
        slip   = self.bc.slippage
        impact = min(size * 0.0001, 0.002)   # tiny impact model
        total  = slip + impact
        return entry * (1 + total * direction)

    @staticmethod
    def _bar_mins(tf: str) -> float:
        return {"1m":1,"5m":5,"15m":15,"30m":30,"1h":60,"4h":240,"1d":1440}.get(tf,60)
