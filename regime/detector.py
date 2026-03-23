"""
regime/detector.py
─────────────────────────────────────────────────────────────────────────────
Market Regime Detection Engine.

Detects four primary regimes and two volatility states independently.
Strategies consult this before deciding whether to trade.

Regime taxonomy:
  TRENDING     — strong directional move, ADX > 25, EMA aligned
  RANGING      — oscillating, ADX < 20, price between Bollinger bands
  COMPRESSION  — very low volatility, coiling, ATR ratio < 0.6
  EXPANSION    — breakout / volatility spike, ATR ratio > 1.5

Volatility state (independent):
  HIGH_VOL     — realised vol > 75th percentile
  LOW_VOL      — realised vol < 25th percentile
  NORMAL_VOL   — in between

Strategy gating (what's allowed per regime):
  TRENDING:    CRT, trend-following — YES  |  mean-reversion — NO
  RANGING:     CRT, mean-reversion  — YES  |  trend-follow   — REDUCED
  COMPRESSION: NO new entries (wait for breakout)
  EXPANSION:   Reduced size, direction filters only

Hurst exponent overlay:
  H > 0.55 → persistent trend → confirms TRENDING
  H < 0.45 → mean-reverting   → confirms RANGING
"""
from __future__ import annotations
import logging
from dataclasses import dataclass
from enum import Enum
from typing import Dict, Optional

import numpy as np
import pandas as pd

from config.settings import AgentConfig

log = logging.getLogger("regime.detector")


class TrendRegime(str, Enum):
    TRENDING    = "TRENDING"
    RANGING     = "RANGING"
    COMPRESSION = "COMPRESSION"
    EXPANSION   = "EXPANSION"
    UNKNOWN     = "UNKNOWN"


class VolRegime(str, Enum):
    HIGH   = "HIGH_VOL"
    NORMAL = "NORMAL_VOL"
    LOW    = "LOW_VOL"


@dataclass
class RegimeState:
    trend:        TrendRegime
    volatility:   VolRegime
    adx:          float
    atr_ratio:    float
    hurst:        float
    ema_aligned:  bool      # fast > slow > far
    slope:        float     # EMA slope
    vol_pct:      float     # percentile of current vol vs history

    @property
    def is_tradeable(self) -> bool:
        """Compression = don't trade (price coiling, no direction)."""
        return self.trend != TrendRegime.COMPRESSION

    @property
    def is_trending(self) -> bool:
        return self.trend == TrendRegime.TRENDING

    @property
    def is_ranging(self) -> bool:
        return self.trend == TrendRegime.RANGING

    @property
    def is_high_vol(self) -> bool:
        return self.volatility == VolRegime.HIGH

    def crt_allowed(self) -> bool:
        """CRT works best in RANGING and TRENDING regimes."""
        return self.trend in (TrendRegime.TRENDING, TrendRegime.RANGING,
                              TrendRegime.EXPANSION)

    def size_scalar(self) -> float:
        """
        Volatility-based size scalar.
        High vol → smaller positions to maintain constant risk.
        """
        if self.trend == TrendRegime.COMPRESSION: return 0.0
        if self.trend == TrendRegime.EXPANSION:   return 0.6
        if self.volatility == VolRegime.HIGH:     return 0.7
        if self.volatility == VolRegime.LOW:      return 1.1
        return 1.0

    def to_dict(self) -> dict:
        return {
            "trend":       self.trend.value,
            "volatility":  self.volatility.value,
            "adx":         round(self.adx, 2),
            "atr_ratio":   round(self.atr_ratio, 3),
            "hurst":       round(self.hurst, 3),
            "ema_aligned": self.ema_aligned,
            "slope":       round(self.slope, 6),
            "vol_pct":     round(self.vol_pct, 1),
            "tradeable":   self.is_tradeable,
            "size_scalar": self.size_scalar(),
        }


class RegimeDetector:
    """
    Multi-indicator regime classifier.
    Stateless — call detect() with a feature-enriched DataFrame.
    """

    def __init__(self, cfg: AgentConfig):
        self.cfg = cfg
        self.rc  = cfg.regime

    def detect(self, df: pd.DataFrame) -> RegimeState:
        """
        Classify current market regime from a feature-enriched DataFrame.
        Returns RegimeState with all regime attributes.
        """
        if df is None or len(df) < 50:
            return self._unknown()

        try:
            row       = df.iloc[-1]
            adx       = float(row.get("adx", 20))
            atr_ratio = float(row.get("atr_ratio", 1.0))
            hurst     = float(row.get("hurst", 0.5))
            slope     = float(row.get("ema_slope", 0.0))
            ema_trend = float(row.get("ema_trend", 0))
            far_trend = float(row.get("ema_far_trend", 0))

            # EMA alignment: fast > slow AND close > far EMA
            ema_aligned = (ema_trend > 0 and far_trend > 0) or \
                          (ema_trend < 0 and far_trend < 0)

            # ── Trend regime ─────────────────────────────────────────
            trend = self._classify_trend(adx, atr_ratio, hurst, slope, ema_aligned)

            # ── Volatility regime ─────────────────────────────────────
            vol_state, vol_pct = self._classify_vol(df)

            state = RegimeState(
                trend       = trend,
                volatility  = vol_state,
                adx         = adx,
                atr_ratio   = atr_ratio,
                hurst       = hurst,
                ema_aligned = ema_aligned,
                slope       = slope,
                vol_pct     = vol_pct,
            )
            log.debug(f"Regime: {state.trend.value} | {state.volatility.value} | "
                      f"ADX={adx:.1f} ATR_ratio={atr_ratio:.2f} H={hurst:.2f}")
            return state

        except Exception as e:
            log.warning(f"Regime detection failed: {e}")
            return self._unknown()

    def detect_multi_tf(
        self, dfs: Dict[str, pd.DataFrame]
    ) -> Dict[str, RegimeState]:
        """Detect regime on multiple timeframes."""
        return {tf: self.detect(df) for tf, df in dfs.items() if df is not None}

    def higher_tf_bias(
        self, dfs: Dict[str, pd.DataFrame], primary_tf: str = "4h"
    ) -> Optional[int]:
        """
        Return directional bias from higher timeframe: +1 bull, -1 bear, 0 neutral.
        Uses the htf EMA trend as confirmation.
        """
        htf_df = dfs.get(primary_tf)
        if htf_df is None or htf_df.empty:
            return 0
        row       = htf_df.iloc[-1]
        ema_trend = float(row.get("ema_trend", 0))
        far_trend = float(row.get("ema_far_trend", 0))
        if ema_trend > 0 and far_trend > 0:  return 1
        if ema_trend < 0 and far_trend < 0:  return -1
        return 0

    # ── Internal classifiers ───────────────────────────────────────────

    def _classify_trend(
        self, adx: float, atr_ratio: float, hurst: float,
        slope: float, ema_aligned: bool
    ) -> TrendRegime:
        rc = self.rc

        # COMPRESSION: very tight range, waiting for breakout
        if atr_ratio < rc.atr_compress_mult:
            return TrendRegime.COMPRESSION

        # EXPANSION: volatility breakout
        if atr_ratio > rc.atr_expand_mult * 1.2:
            return TrendRegime.EXPANSION

        # TRENDING: strong directional move
        trending = (
            adx > rc.adx_trending and
            ema_aligned and
            abs(slope) > rc.slope_thresh and
            hurst > 0.52   # slight persistence
        )
        if trending:
            return TrendRegime.TRENDING

        # Everything else = RANGING
        return TrendRegime.RANGING

    def _classify_vol(
        self, df: pd.DataFrame
    ) -> tuple[VolRegime, float]:
        """
        Volatility regime based on rolling percentile of realised volatility.
        """
        rc = self.rc
        if "volatility" not in df.columns:
            return VolRegime.NORMAL, 50.0
        vols = df["volatility"].dropna()
        if len(vols) < 20:
            return VolRegime.NORMAL, 50.0
        cur  = float(vols.iloc[-1])
        pct  = float(pd.Series(vols).rank(pct=True).iloc[-1] * 100)
        if pct >= rc.vol_high_pct:  return VolRegime.HIGH, pct
        if pct <= rc.vol_low_pct:   return VolRegime.LOW,  pct
        return VolRegime.NORMAL, pct

    @staticmethod
    def _unknown() -> RegimeState:
        return RegimeState(
            trend=TrendRegime.UNKNOWN, volatility=VolRegime.NORMAL,
            adx=0, atr_ratio=1.0, hurst=0.5,
            ema_aligned=False, slope=0.0, vol_pct=50.0
        )
