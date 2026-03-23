"""
strategies/crt.py
─────────────────────────────────────────────────────────────────────────────
Enhanced CRT (Candle Range Theory) Strategy — V2.

Core rules:
  1. Range candle:  body/range <= threshold -> indecision / consolidation
  2. Sweep:         next bar wick pierces range H or L, closes back inside
  3. Confirmation:  bar after sweep confirms direction (micro BOS or engulfing)
  4. Direction:     opposite to the sweep (stop-hunt reversal)

V2.1 enhancements over V1:
  - 3-bar pattern: range -> sweep -> confirmation (was 2-bar)
  - Displacement factor in scoring (impulse strength after sweep)
  - Structure-based SL (sweep extreme + small buffer, not arbitrary ATR)
  - Entry at range midpoint (better R:R) but ONLY after confirmation validates
  - Tighter TP model: 1R/2R/3R at 50%/30%/20%
  - Score threshold configurable (default 0.60)
  - Session limit: max 1 trade per symbol per UTC day
  - EXPANSION regime blocked by default
"""
from __future__ import annotations
import logging, time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Optional, Tuple
import numpy as np
import pandas as pd
from config.settings import AgentConfig
from regime.detector import RegimeState, TrendRegime

log = logging.getLogger("strategies.crt")


class SignalType(str, Enum):
    LONG    = "long"
    SHORT   = "short"
    NEUTRAL = "neutral"


@dataclass
class Signal:
    signal_type:  SignalType
    symbol:       str
    timeframe:    str
    strategy:     str
    score:        float
    entry:        float
    sl:           float
    tp1:          float
    tp2:          float
    tp3:          float
    atr:          float
    regime:       str         = "UNKNOWN"
    htf_bias:     int         = 0
    confirmation: str         = ""
    displacement: float       = 0.0
    features:     dict        = field(default_factory=dict)
    timestamp:    float       = field(default_factory=time.time)
    reason:       str         = ""

    @property
    def is_tradeable(self) -> bool:
        return self.signal_type != SignalType.NEUTRAL

    @property
    def direction(self) -> int:
        return 1 if self.signal_type == SignalType.LONG else -1

    def risk(self) -> float:
        return abs(self.entry - self.sl)

    def to_dict(self) -> dict:
        return {k: (v.value if isinstance(v, Enum) else v)
                for k, v in self.__dict__.items()}


class CRTStrategy:
    name = "CRT"

    def __init__(self, cfg: AgentConfig):
        self.cfg      = cfg
        self.crt      = cfg.crt
        self.risk     = cfg.risk
        self._cooldown: dict = {}           # {sym:tf: last_signal_bar}
        self._session_trades: dict = {}     # {"sym:YYYY-MM-DD": count}

    def generate_signal(
        self,
        df:       pd.DataFrame,
        symbol:   str,
        tf:       str,
        regime:   Optional[RegimeState] = None,
        htf_bias: int = 0,
    ) -> Signal:
        try:
            return self._scan(df, symbol, tf, regime, htf_bias)
        except Exception as e:
            log.error(f"CRT error {symbol}/{tf}: {e}", exc_info=True)
            return self._neutral(symbol, tf, f"error:{e}")

    def generate_ltf_confirmation(
        self,
        ltf_df:     pd.DataFrame,
        htf_signal: Signal,
        ltf_tf:     str,
        regime:     Optional[RegimeState] = None,
    ) -> Optional[Signal]:
        """Check LTF data for directional confirmation of an HTF signal.

        Uses a softer check than full CRT: looks for BOS (break of structure),
        engulfing, or momentum shift in the HTF signal's direction within
        the recent LTF bars.

        First tries full CRT pattern on LTF (best entry). Falls back to
        simple BOS/momentum check (uses HTF entry with tighter SL from LTF).

        Returns a confirmed signal or None.
        """
        if ltf_df is None or len(ltf_df) < 5:
            return None

        d = htf_signal.direction  # 1=long, -1=short

        # --- Attempt 1: Full CRT pattern on LTF (best case — refined entry) ---
        if len(ltf_df) >= 10:
            ltf_sig = self.generate_signal(
                ltf_df, htf_signal.symbol, ltf_tf,
                regime=regime, htf_bias=d,
            )
            if (ltf_sig.is_tradeable
                    and ltf_sig.direction == d
                    and ltf_sig.score >= self.crt.ltf_min_score):
                ltf_sig.tp1 = htf_signal.tp1
                ltf_sig.tp2 = htf_signal.tp2
                ltf_sig.tp3 = htf_signal.tp3
                ltf_sig.reason = (
                    f"LTF-CRT {ltf_sig.reason} | "
                    f"HTF={htf_signal.timeframe} score={htf_signal.score:.3f}"
                )
                return ltf_sig

        # --- Attempt 2: Soft BOS / momentum confirmation on LTF ---
        # Check last 3-5 LTF bars for directional confirmation
        recent = ltf_df.iloc[-5:]
        last = recent.iloc[-1]
        prev = recent.iloc[-2]

        confirmed = False
        conf_type = ""

        # BOS: last bar closes beyond prev bar's extreme in signal direction
        if d > 0:
            bos = float(last["close"]) > float(prev["high"])
            engulf = (float(last["close"]) > float(last["open"])
                      and abs(last["close"] - last["open"]) > abs(prev["close"] - prev["open"]))
            # Momentum: 2+ consecutive bullish closes
            momentum = all(
                float(recent.iloc[j]["close"]) > float(recent.iloc[j]["open"])
                for j in range(-2, 0)
            )
        else:
            bos = float(last["close"]) < float(prev["low"])
            engulf = (float(last["close"]) < float(last["open"])
                      and abs(last["close"] - last["open"]) > abs(prev["close"] - prev["open"]))
            momentum = all(
                float(recent.iloc[j]["close"]) < float(recent.iloc[j]["open"])
                for j in range(-2, 0)
            )

        if bos:
            confirmed, conf_type = True, "ltf_bos"
        elif engulf:
            confirmed, conf_type = True, "ltf_engulf"
        elif momentum:
            confirmed, conf_type = True, "ltf_momentum"

        if not confirmed:
            return None

        # Build signal using HTF levels but with LTF-refined SL
        # SL = LTF recent swing low (long) or swing high (short) + buffer
        atr = float(last.get("atr", abs(last["high"] - last["low"])))
        sl_buf = atr * self.risk.sl_buffer_atr

        if d > 0:
            ltf_sl = float(recent["low"].min()) - sl_buf
        else:
            ltf_sl = float(recent["high"].max()) + sl_buf

        # Use tighter of HTF SL or LTF SL (LTF should be tighter)
        if d > 0:
            sl = max(ltf_sl, htf_signal.sl)  # tighter = higher for longs
        else:
            sl = min(ltf_sl, htf_signal.sl)  # tighter = lower for shorts

        return Signal(
            signal_type  = htf_signal.signal_type,
            symbol       = htf_signal.symbol,
            timeframe    = ltf_tf,
            strategy     = self.name,
            score        = htf_signal.score,
            entry        = htf_signal.entry,
            sl           = round(sl, 6),
            tp1          = htf_signal.tp1,
            tp2          = htf_signal.tp2,
            tp3          = htf_signal.tp3,
            atr          = htf_signal.atr,
            regime       = htf_signal.regime,
            htf_bias     = d,
            confirmation = conf_type,
            displacement = htf_signal.displacement,
            features     = htf_signal.features,
            reason       = (
                f"LTF-{conf_type} confirmed | "
                f"HTF={htf_signal.timeframe} score={htf_signal.score:.3f} "
                f"SL {'tightened' if sl != htf_signal.sl else 'kept'}"
            ),
        )

    def _scan(
        self, df, symbol, tf, regime: Optional[RegimeState], htf_bias: int
    ) -> Signal:
        if df is None or len(df) < 10:
            return self._neutral(symbol, tf, "insufficient data")

        cur = len(df) - 1

        # Cooldown
        key = f"{symbol}:{tf}"
        if cur - self._cooldown.get(key, 0) < self.crt.cooldown_bars:
            return self._neutral(symbol, tf, "cooldown")

        # Regime gate
        if regime and not regime.crt_allowed():
            return self._neutral(symbol, tf, f"regime gate: {regime.trend.value}")

        # EXPANSION block (configurable)
        if regime and regime.trend == TrendRegime.EXPANSION and not self.crt.allow_expansion:
            return self._neutral(symbol, tf, "expansion blocked")

        # Session limit: max N trades per symbol per UTC day
        bar_date = self._bar_date(df.iloc[cur])
        session_key = f"{symbol}:{bar_date}"
        if self._session_trades.get(session_key, 0) >= self.crt.max_trades_per_session:
            return self._neutral(symbol, tf, "session limit")

        threshold = self._threshold(regime)

        # 3-bar pattern: range(i-2) + sweep(i-1) + confirmation(i)
        min_idx = max(cur - 5, 2)
        for i in range(cur, min_idx, -1):
            rc = df.iloc[i - 2]   # range candle
            sc = df.iloc[i - 1]   # sweep candle
            cc = df.iloc[i]       # confirmation candle

            if not self._is_range(rc, threshold):
                continue

            sweep_dir, sweep_score = self._sweep(rc, sc, df)
            if sweep_dir == 0:
                continue

            # Confirmation check
            if self.crt.require_confirmation:
                confirmed, conf_type = self._is_confirmed(sc, cc, sweep_dir)
                if not confirmed:
                    continue
            else:
                conf_type = "legacy"

            # Displacement
            atr = float(rc.get("atr", abs(rc["high"] - rc["low"])))
            disp_score = self._displacement(sc, cc, sweep_dir, atr)

            # HTF bias filter
            if htf_bias != 0 and htf_bias != sweep_dir:
                sweep_score *= 0.5

            score = self._score(rc, sc, sweep_dir, regime, sweep_score, disp_score)
            if score < self.crt.min_score:
                continue

            sig = self._build(rc, sc, cc, sweep_dir, score, symbol, tf,
                              atr, regime, htf_bias, conf_type, disp_score)
            self._cooldown[key] = cur
            self._session_trades[session_key] = self._session_trades.get(session_key, 0) + 1
            log.info(
                f"CRT SIGNAL {symbol}/{tf} "
                f"{'LONG' if sweep_dir>0 else 'SHORT'} "
                f"score={score:.3f} regime={regime.trend.value if regime else '?'} "
                f"conf={conf_type} disp={disp_score:.2f}"
            )
            return sig

        return self._neutral(symbol, tf, "no setup")

    # ── Pattern detection ─────────────────────────────────────────────

    def _is_range(self, rc: pd.Series, threshold: float) -> bool:
        rng = rc["high"] - rc["low"]
        if rng <= 0: return False
        return (abs(rc["close"] - rc["open"]) / rng) <= threshold

    def _sweep(
        self, rc: pd.Series, sc: pd.Series, df: pd.DataFrame
    ) -> Tuple[int, float]:
        atr     = float(rc.get("atr", abs(rc["high"] - rc["low"])))
        if atr <= 0: return 0, 0.0
        min_p   = atr * self.crt.min_sweep_atr

        # Bullish sweep: wick below range low, close back above it -> LONG
        if sc["low"] < rc["low"] - min_p and sc["close"] > rc["low"]:
            depth = (rc["low"] - sc["low"]) / atr
            return 1, float(min(depth / 0.5, 1.0))

        # Bearish sweep: wick above range high, close back below it -> SHORT
        if sc["high"] > rc["high"] + min_p and sc["close"] < rc["high"]:
            depth = (sc["high"] - rc["high"]) / atr
            return -1, float(min(depth / 0.5, 1.0))

        return 0, 0.0

    def _is_confirmed(
        self, sc: pd.Series, cc: pd.Series, sweep_dir: int
    ) -> Tuple[bool, str]:
        """Check if confirmation candle validates the setup."""
        conf_type = self.crt.confirmation_type

        cc_body = abs(cc["close"] - cc["open"])
        sc_body = abs(sc["close"] - sc["open"])

        if sweep_dir > 0:  # LONG
            bos    = cc["close"] > sc["close"]
            engulf = (cc["close"] > cc["open"]) and (cc_body > sc_body)
        else:  # SHORT
            bos    = cc["close"] < sc["close"]
            engulf = (cc["close"] < cc["open"]) and (cc_body > sc_body)

        if conf_type == "bos":
            return bos, ("bos" if bos else "")
        elif conf_type == "engulf":
            return engulf, ("engulf" if engulf else "")
        else:  # "any"
            if bos:    return True, "bos"
            if engulf: return True, "engulf"
            return False, ""

    def _displacement(
        self, sc: pd.Series, cc: pd.Series, sweep_dir: int, atr: float
    ) -> float:
        """Measure impulse strength after sweep."""
        if atr <= 0:
            return 0.0
        if sweep_dir > 0:
            disp = (cc["close"] - sc["low"]) / atr
        else:
            disp = (sc["high"] - cc["close"]) / atr

        if disp < self.crt.min_displacement_atr:
            return 0.0
        return float(np.clip(disp / 1.0, 0, 1))

    def _score(
        self, rc, sc, sweep_dir, regime: Optional[RegimeState],
        sweep_score: float, disp_score: float
    ) -> float:
        c = self.crt

        # Close conviction
        rng = rc["high"] - rc["low"]
        if rng > 0:
            s_conv = ((sc["close"]-rc["low"])/rng if sweep_dir > 0
                      else (rc["high"]-sc["close"])/rng)
        else:
            s_conv = 0.5
        s_conv = float(np.clip(s_conv, 0, 1))

        # Volume confirmation
        vol_ratio = float(sc.get("vol_ratio", 1.0))
        s_vol     = float(np.clip(vol_ratio / 2.0, 0, 1))

        # Regime alignment
        s_regime  = self._regime_score(sweep_dir, regime, sc)

        composite = (c.w_sweep_depth  * sweep_score +
                     c.w_conviction   * s_conv +
                     c.w_volume       * s_vol +
                     c.w_regime       * s_regime +
                     c.w_displacement * disp_score)
        return round(float(np.clip(composite, 0, 1)), 4)

    def _regime_score(self, dir, regime: Optional[RegimeState], sc) -> float:
        if regime is None: return 0.5
        ema = float(sc.get("ema_trend", 0))
        aligned = (dir > 0 and ema > 0) or (dir < 0 and ema < 0)
        return {
            TrendRegime.COMPRESSION: 0.1,
            TrendRegime.RANGING:     0.5,
            TrendRegime.TRENDING:    0.9 if aligned else 0.35,
            TrendRegime.EXPANSION:   0.75,
        }.get(regime.trend, 0.5)

    def _threshold(self, regime: Optional[RegimeState]) -> float:
        if regime is None: return self.crt.body_ratio
        return {
            TrendRegime.TRENDING:    self.crt.body_ratio_trend,
            TrendRegime.RANGING:     self.crt.body_ratio_range,
            TrendRegime.COMPRESSION: self.crt.body_ratio_range + 0.05,
            TrendRegime.EXPANSION:   self.crt.body_ratio_trend,
        }.get(regime.trend, self.crt.body_ratio)

    def _build(
        self, rc, sc, cc, sweep_dir, score, symbol, tf,
        atr, regime, htf_bias, conf_type, disp_score
    ) -> Signal:
        # Entry at range midpoint (better R:R) — confirmation already validated
        midpoint = (float(rc["high"]) + float(rc["low"])) / 2.0
        entry    = midpoint

        # Structure-based SL: just beyond sweep extreme + small buffer
        sl_buf = atr * self.risk.sl_buffer_atr
        sl     = (sc["low"]  - sl_buf) if sweep_dir > 0 else (sc["high"] + sl_buf)

        risk   = max(abs(entry - sl), atr * 0.1)
        d      = sweep_dir
        return Signal(
            signal_type  = SignalType.LONG if d > 0 else SignalType.SHORT,
            symbol       = symbol,
            timeframe    = tf,
            strategy     = self.name,
            score        = score,
            entry        = round(entry, 6),
            sl           = round(sl, 6),
            tp1          = round(entry + d * risk * self.risk.tp1_r, 6),
            tp2          = round(entry + d * risk * self.risk.tp2_r, 6),
            tp3          = round(entry + d * risk * self.risk.tp3_r, 6),
            atr          = round(atr, 6),
            regime       = regime.trend.value if regime else "UNKNOWN",
            htf_bias     = htf_bias,
            confirmation = conf_type,
            displacement = round(disp_score, 4),
            features     = {
                "body_ratio":  float(rc.get("body_ratio", 0)),
                "vol_ratio":   float(sc.get("vol_ratio", 1)),
                "rsi":         float(sc.get("rsi", 50)),
                "adx":         float(sc.get("adx", 20)),
                "hurst":       float(sc.get("hurst", 0.5)),
                "vwap_dev":    float(sc.get("vwap_dev", 0)),
                "atr_ratio":   float(sc.get("atr_ratio", 1)),
                "ema_trend":   float(sc.get("ema_trend", 0)),
            },
            reason = (
                f"CRT {'LONG' if d>0 else 'SHORT'}: "
                f"range=[{rc['low']:.4f},{rc['high']:.4f}] "
                f"sweep={'low' if d>0 else 'high'} "
                f"conf={conf_type} disp={disp_score:.2f} "
                f"score={score:.3f} htf_bias={htf_bias:+d}"
            ),
        )

    def _neutral(self, symbol, tf, reason="") -> Signal:
        return Signal(
            signal_type=SignalType.NEUTRAL,
            symbol=symbol, timeframe=tf, strategy=self.name,
            score=0, entry=0, sl=0, tp1=0, tp2=0, tp3=0, atr=0,
            reason=reason,
        )

    @staticmethod
    def _bar_date(bar: pd.Series) -> str:
        """Extract UTC date string from bar timestamp."""
        ts = bar.get("time", 0)
        if ts > 0:
            return datetime.fromtimestamp(ts / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
        return "unknown"
