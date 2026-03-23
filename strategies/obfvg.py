"""
strategies/obfvg.py
----------------------------------------------------------------------
Order Block (OB) + Fair Value Gap (FVG) Smart Money Concepts Strategy.

Core logic:
  1. Detect Order Blocks: last opposing candle before a strong displacement
  2. Detect Fair Value Gaps: 3-candle imbalance (gap between candle[i-2] and candle[i])
  3. Track active zones, expire old / mitigated ones
  4. Signal when price returns to a fresh OB or FVG zone with confirmation
  5. Confluence: OB + FVG overlap = highest conviction

Entry:  zone midpoint (OB body center or FVG 50% fill)
SL:     beyond zone extreme + ATR buffer
TP:     1R / 2R / 3R (same risk model as CRT)
"""
from __future__ import annotations
import logging, time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from config.settings import AgentConfig
from regime.detector import RegimeState, TrendRegime
from strategies.crt import Signal, SignalType

log = logging.getLogger("strategies.obfvg")


# ── Internal zone tracking ───────────────────────────────────────────

@dataclass
class OrderBlock:
    type:         str       # "bullish" or "bearish"
    high:         float     # zone upper bound (max of open, close)
    low:          float     # zone lower bound (min of open, close)
    displacement: float     # strength of move away (ATR multiples)
    volume:       float     # volume of OB candle
    bar_index:    int       # bar index where OB formed
    mitigated:    bool = False

    @property
    def mid(self) -> float:
        return (self.high + self.low) / 2.0


@dataclass
class FairValueGap:
    type:      str       # "bullish" or "bearish"
    high:      float     # FVG zone upper bound
    low:       float     # FVG zone lower bound
    width:     float     # gap width
    bar_index: int       # bar index where FVG formed
    filled:    bool = False

    @property
    def mid(self) -> float:
        return (self.high + self.low) / 2.0


# ── Strategy ─────────────────────────────────────────────────────────

class OBFVGStrategy:
    name = "OBFVG"

    def __init__(self, cfg: AgentConfig):
        self.cfg   = cfg
        self.oc    = cfg.obfvg
        self.risk  = cfg.risk

        # State per "SYM:TF" key
        self._obs:  Dict[str, List[OrderBlock]]  = {}
        self._fvgs: Dict[str, List[FairValueGap]] = {}

        # Cooldown & session limits (same pattern as CRT)
        self._last_signal_bar: Dict[str, int]  = {}
        self._session_trades:  Dict[str, int]  = {}
        self._last_session:    Dict[str, str]  = {}

    # ── Public API ───────────────────────────────────────────────────

    def generate_signal(
        self,
        df: pd.DataFrame,
        symbol: str,
        tf: str,
        regime: Optional[RegimeState] = None,
        htf_bias: int = 0,
    ) -> Signal:
        """Main entry — returns Signal (NEUTRAL if no setup)."""
        try:
            return self._scan(df, symbol, tf, regime, htf_bias)
        except Exception as e:
            log.error(f"OBFVG scan error {symbol}/{tf}: {e}", exc_info=True)
            return self._neutral(symbol, tf)

    def generate_ltf_confirmation(
        self,
        ltf_df: pd.DataFrame,
        htf_signal: Signal,
        ltf_tf: str,
        regime: Optional[RegimeState] = None,
    ) -> Optional[Signal]:
        """Soft LTF confirmation — BOS / engulf / momentum (same as CRT)."""
        if ltf_df is None or len(ltf_df) < 5:
            return None

        d = htf_signal.direction
        recent = ltf_df.iloc[-5:]
        last = recent.iloc[-1]
        prev = recent.iloc[-2]

        confirmed = False
        conf_type = ""

        if d > 0:
            bos = float(last["close"]) > float(prev["high"])
            engulf = (float(last["close"]) > float(last["open"])
                      and abs(last["close"] - last["open"]) > abs(prev["close"] - prev["open"]))
            momentum = all(
                float(recent.iloc[j]["close"]) > float(recent.iloc[j]["open"])
                for j in range(-2, 0))
        else:
            bos = float(last["close"]) < float(prev["low"])
            engulf = (float(last["close"]) < float(last["open"])
                      and abs(last["close"] - last["open"]) > abs(prev["close"] - prev["open"]))
            momentum = all(
                float(recent.iloc[j]["close"]) < float(recent.iloc[j]["open"])
                for j in range(-2, 0))

        if bos:
            confirmed, conf_type = True, "ltf_bos"
        elif engulf:
            confirmed, conf_type = True, "ltf_engulf"
        elif momentum:
            confirmed, conf_type = True, "ltf_momentum"

        if not confirmed:
            return None

        # Tighten SL using LTF swing
        atr = float(last.get("atr", abs(last["high"] - last["low"])))
        sl_buf = atr * self.risk.sl_buffer_atr
        if d > 0:
            ltf_sl = float(recent["low"].min()) - sl_buf
            sl = max(ltf_sl, htf_signal.sl)
        else:
            ltf_sl = float(recent["high"].max()) + sl_buf
            sl = min(ltf_sl, htf_signal.sl)

        return Signal(
            signal_type=htf_signal.signal_type,
            symbol=htf_signal.symbol,
            timeframe=ltf_tf,
            strategy=self.name,
            score=htf_signal.score,
            entry=htf_signal.entry,
            sl=round(sl, 6),
            tp1=htf_signal.tp1, tp2=htf_signal.tp2, tp3=htf_signal.tp3,
            atr=htf_signal.atr,
            regime=htf_signal.regime,
            htf_bias=d,
            confirmation=conf_type,
            displacement=htf_signal.displacement,
            features=htf_signal.features,
            reason=(f"LTF-{conf_type} confirmed | "
                    f"HTF={htf_signal.timeframe} score={htf_signal.score:.3f} "
                    f"SL {'tightened' if sl != htf_signal.sl else 'kept'}"),
        )

    # ── Core scan ────────────────────────────────────────────────────

    def _scan(
        self, df: pd.DataFrame, sym: str, tf: str,
        regime: Optional[RegimeState], htf_bias: int,
    ) -> Signal:
        if len(df) < 20:
            return self._neutral(sym, tf)

        key = f"{sym}:{tf}"

        # Session limit check
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        if self._last_session.get(key) != today:
            self._session_trades[key] = 0
            self._last_session[key] = today
        if self._session_trades.get(key, 0) >= self.oc.max_trades_per_session:
            return self._neutral(sym, tf)

        # Regime gate
        if regime and regime.trend == TrendRegime.COMPRESSION:
            return self._neutral(sym, tf)

        atr = float(df["atr"].iloc[-1]) if "atr" in df.columns else 0
        if atr <= 0:
            return self._neutral(sym, tf)

        # 1. Detect new OBs and FVGs
        self._detect_order_blocks(df, key, atr)
        self._detect_fvgs(df, key, atr)

        # 2. Update mitigation / fill status
        cur_bar = len(df) - 1
        self._update_ob_status(df, key, cur_bar)
        self._update_fvg_status(df, key, cur_bar)

        # 3. Find entry opportunities
        last = df.iloc[-1]
        prev = df.iloc[-2]
        px   = float(last["close"])

        best_signal = None
        best_score  = 0.0

        # Check OB entries
        obs = self._obs.get(key, [])
        for ob in obs:
            if ob.mitigated:
                continue
            sig = self._check_ob_entry(df, ob, px, last, prev, atr,
                                        sym, tf, regime, htf_bias, key)
            if sig and sig.score > best_score:
                best_signal = sig
                best_score  = sig.score

        # Check FVG entries
        fvgs = self._fvgs.get(key, [])
        for fvg in fvgs:
            if fvg.filled:
                continue
            sig = self._check_fvg_entry(df, fvg, px, last, prev, atr,
                                         sym, tf, regime, htf_bias, key)
            if sig and sig.score > best_score:
                best_signal = sig
                best_score  = sig.score

        if best_signal:
            self._last_signal_bar[key] = cur_bar
            self._session_trades[key] = self._session_trades.get(key, 0) + 1
            return best_signal

        return self._neutral(sym, tf)

    # ── OB detection ─────────────────────────────────────────────────

    def _detect_order_blocks(self, df: pd.DataFrame, key: str, atr: float):
        """Scan for new order blocks in the data."""
        if key not in self._obs:
            self._obs[key] = []

        n = len(df)
        lookback = min(n - 3, self.oc.ob_max_age_bars)

        for i in range(n - 3, max(n - lookback - 3, 2), -1):
            candle = df.iloc[i]
            c_open  = float(candle["open"])
            c_close = float(candle["close"])
            c_high  = float(candle["high"])
            c_low   = float(candle["low"])

            is_bearish = c_close < c_open
            is_bullish = c_close > c_open

            # Measure displacement in the 3 bars AFTER this candle
            if i + 3 >= n:
                continue

            disp_bars = df.iloc[i+1:i+4]
            disp_high = float(disp_bars["high"].max())
            disp_low  = float(disp_bars["low"].min())

            # Bullish OB: bearish candle followed by strong bullish displacement
            if is_bearish:
                up_move = disp_high - c_high
                if up_move >= self.oc.ob_displacement_atr * atr:
                    ob = OrderBlock(
                        type="bullish",
                        high=max(c_open, c_close),
                        low=min(c_open, c_close),
                        displacement=up_move / atr,
                        volume=float(candle.get("volume", 0)),
                        bar_index=i,
                    )
                    if not self._ob_exists(key, ob):
                        self._obs[key].append(ob)

            # Bearish OB: bullish candle followed by strong bearish displacement
            if is_bullish:
                down_move = c_low - disp_low
                if down_move >= self.oc.ob_displacement_atr * atr:
                    ob = OrderBlock(
                        type="bearish",
                        high=max(c_open, c_close),
                        low=min(c_open, c_close),
                        displacement=down_move / atr,
                        volume=float(candle.get("volume", 0)),
                        bar_index=i,
                    )
                    if not self._ob_exists(key, ob):
                        self._obs[key].append(ob)

        # Cleanup: remove old, keep strongest
        cur_bar = len(df) - 1
        self._obs[key] = [
            ob for ob in self._obs[key]
            if not ob.mitigated and (cur_bar - ob.bar_index) <= self.oc.ob_max_age_bars
        ]
        # Keep only top N by displacement
        self._obs[key].sort(key=lambda x: x.displacement, reverse=True)
        self._obs[key] = self._obs[key][:self.oc.ob_max_active]

    def _ob_exists(self, key: str, new_ob: OrderBlock) -> bool:
        """Check if an OB at the same bar already tracked."""
        for ob in self._obs.get(key, []):
            if ob.bar_index == new_ob.bar_index:
                return True
        return False

    def _update_ob_status(self, df: pd.DataFrame, key: str, cur_bar: int):
        """Mark OBs as mitigated if price traded fully through the zone."""
        for ob in self._obs.get(key, []):
            if ob.mitigated:
                continue
            # Check bars since OB formed
            start = ob.bar_index + 1
            for j in range(start, cur_bar + 1):
                bar = df.iloc[j]
                if ob.type == "bullish":
                    # Mitigated if price dropped below OB low
                    if float(bar["close"]) < ob.low:
                        ob.mitigated = True
                        break
                else:
                    # Mitigated if price closed above OB high
                    if float(bar["close"]) > ob.high:
                        ob.mitigated = True
                        break

    # ── FVG detection ────────────────────────────────────────────────

    def _detect_fvgs(self, df: pd.DataFrame, key: str, atr: float):
        """Scan for Fair Value Gaps (3-candle imbalances)."""
        if key not in self._fvgs:
            self._fvgs[key] = []

        n = len(df)
        lookback = min(n - 2, self.oc.fvg_max_age_bars)

        for i in range(n - 1, max(n - lookback - 1, 2), -1):
            c0 = df.iloc[i - 2]  # first candle
            c2 = df.iloc[i]      # third candle

            c0_high = float(c0["high"])
            c0_low  = float(c0["low"])
            c2_high = float(c2["high"])
            c2_low  = float(c2["low"])

            # Bullish FVG: gap up — candle[i-2].high < candle[i].low
            if c0_high < c2_low:
                width = c2_low - c0_high
                if width >= self.oc.fvg_min_gap_atr * atr:
                    fvg = FairValueGap(
                        type="bullish",
                        high=c2_low,    # top of gap
                        low=c0_high,    # bottom of gap
                        width=width,
                        bar_index=i - 1,  # middle candle
                    )
                    if not self._fvg_exists(key, fvg):
                        self._fvgs[key].append(fvg)

            # Bearish FVG: gap down — candle[i-2].low > candle[i].high
            if c0_low > c2_high:
                width = c0_low - c2_high
                if width >= self.oc.fvg_min_gap_atr * atr:
                    fvg = FairValueGap(
                        type="bearish",
                        high=c0_low,    # top of gap
                        low=c2_high,    # bottom of gap
                        width=width,
                        bar_index=i - 1,
                    )
                    if not self._fvg_exists(key, fvg):
                        self._fvgs[key].append(fvg)

        # Cleanup old
        cur_bar = len(df) - 1
        self._fvgs[key] = [
            fvg for fvg in self._fvgs[key]
            if not fvg.filled and (cur_bar - fvg.bar_index) <= self.oc.fvg_max_age_bars
        ]

    def _fvg_exists(self, key: str, new_fvg: FairValueGap) -> bool:
        for fvg in self._fvgs.get(key, []):
            if fvg.bar_index == new_fvg.bar_index and fvg.type == new_fvg.type:
                return True
        return False

    def _update_fvg_status(self, df: pd.DataFrame, key: str, cur_bar: int):
        """Mark FVGs as filled if price traded fully through the gap."""
        for fvg in self._fvgs.get(key, []):
            if fvg.filled:
                continue
            start = fvg.bar_index + 2
            for j in range(start, cur_bar + 1):
                bar = df.iloc[j]
                if fvg.type == "bullish":
                    # Filled if price dropped below FVG low
                    if float(bar["close"]) < fvg.low:
                        fvg.filled = True
                        break
                else:
                    # Filled if price closed above FVG high
                    if float(bar["close"]) > fvg.high:
                        fvg.filled = True
                        break

    # ── Entry checks ─────────────────────────────────────────────────

    def _check_ob_entry(
        self, df, ob: OrderBlock, px: float,
        last, prev, atr: float,
        sym: str, tf: str,
        regime: Optional[RegimeState], htf_bias: int, key: str,
    ) -> Optional[Signal]:
        """Check if price is touching OB zone with confirmation."""
        # Cooldown check
        cur_bar = len(df) - 1
        if cur_bar - self._last_signal_bar.get(key, -999) < self.oc.cooldown_bars:
            return None

        # Price must be inside or touching the OB zone
        in_zone = ob.low <= px <= ob.high

        # Or just touched (wick into zone)
        wick_touch = (float(last["low"]) <= ob.high and float(last["high"]) >= ob.low)

        if not in_zone and not wick_touch:
            return None

        # Directional confirmation
        d = 1 if ob.type == "bullish" else -1
        if not self._has_confirmation(last, prev, d):
            return None

        # Check confluence with FVGs
        confluence = False
        for fvg in self._fvgs.get(key, []):
            if fvg.filled:
                continue
            if ((fvg.type == "bullish" and d > 0) or
                (fvg.type == "bearish" and d < 0)):
                # Check zone overlap
                overlap = min(ob.high, fvg.high) - max(ob.low, fvg.low)
                if overlap > 0:
                    confluence = True
                    break

        # Score
        score = self._score_ob(ob, atr, confluence, df, regime, htf_bias, d)
        if score < self.oc.min_score:
            return None

        # Build signal
        return self._build_signal(
            d, ob.mid, ob.low if d > 0 else ob.high,
            atr, score, sym, tf, regime, htf_bias,
            f"OB-{'bull' if d>0 else 'bear'} disp={ob.displacement:.1f}ATR"
            + (" +FVG confluence" if confluence else ""),
            df,
        )

    def _check_fvg_entry(
        self, df, fvg: FairValueGap, px: float,
        last, prev, atr: float,
        sym: str, tf: str,
        regime: Optional[RegimeState], htf_bias: int, key: str,
    ) -> Optional[Signal]:
        """Check if price is filling FVG with confirmation."""
        cur_bar = len(df) - 1
        if cur_bar - self._last_signal_bar.get(key, -999) < self.oc.cooldown_bars:
            return None

        # Price must be inside FVG zone (filling it)
        fill_level = fvg.low + (fvg.high - fvg.low) * self.oc.fvg_fill_pct
        in_zone = fvg.low <= px <= fvg.high
        wick_touch = (float(last["low"]) <= fvg.high and float(last["high"]) >= fvg.low)

        if not in_zone and not wick_touch:
            return None

        d = 1 if fvg.type == "bullish" else -1
        if not self._has_confirmation(last, prev, d):
            return None

        # Check confluence with OBs
        confluence = False
        for ob in self._obs.get(key, []):
            if ob.mitigated:
                continue
            if ((ob.type == "bullish" and d > 0) or
                (ob.type == "bearish" and d < 0)):
                overlap = min(ob.high, fvg.high) - max(ob.low, fvg.low)
                if overlap > 0:
                    confluence = True
                    break

        score = self._score_fvg(fvg, atr, confluence, df, regime, htf_bias, d)
        if score < self.oc.min_score:
            return None

        # Entry at fill level
        entry = fill_level if d > 0 else fvg.low + (fvg.high - fvg.low) * (1.0 - self.oc.fvg_fill_pct)

        return self._build_signal(
            d, entry, fvg.low if d > 0 else fvg.high,
            atr, score, sym, tf, regime, htf_bias,
            f"FVG-{'bull' if d>0 else 'bear'} width={fvg.width/atr:.2f}ATR"
            + (" +OB confluence" if confluence else ""),
            df,
        )

    # ── Confirmation ─────────────────────────────────────────────────

    def _has_confirmation(self, last, prev, direction: int) -> bool:
        """Check for BOS or engulfing in the expected direction."""
        c = float(last["close"])
        o = float(last["open"])
        ph = float(prev["high"])
        pl = float(prev["low"])
        pc = float(prev["close"])
        po = float(prev["open"])

        if direction > 0:
            bos = c > ph                    # close above prev high
            engulf = (c > o and             # bullish candle
                      abs(c - o) > abs(pc - po))  # bigger body
            return bos or engulf
        else:
            bos = c < pl                    # close below prev low
            engulf = (c < o and             # bearish candle
                      abs(c - o) > abs(pc - po))
            return bos or engulf

    # ── Scoring ──────────────────────────────────────────────────────

    def _score_ob(
        self, ob: OrderBlock, atr: float, confluence: bool,
        df: pd.DataFrame, regime: Optional[RegimeState],
        htf_bias: int, d: int,
    ) -> float:
        oc = self.oc
        scores = {}

        # OB displacement strength (normalized 0-1, capped at 4x ATR)
        scores["ob"] = min(1.0, ob.displacement / 4.0)

        # FVG width (0 if no confluence)
        scores["fvg"] = 0.0

        # Confluence
        scores["conf"] = (1.0 + oc.confluence_bonus) if confluence else 0.0

        # Volume
        vol_ratio = float(df.iloc[-1].get("vol_ratio", 1.0))
        scores["vol"] = min(1.0, vol_ratio / 2.0)

        # Regime
        scores["regime"] = self._regime_score(regime)

        # HTF bias
        scores["htf"] = 1.0 if (htf_bias * d > 0) else (0.5 if htf_bias == 0 else 0.2)

        total = (
            oc.w_ob_strength * scores["ob"]
            + oc.w_fvg_width * scores["fvg"]
            + oc.w_confluence * scores["conf"]
            + oc.w_volume * scores["vol"]
            + oc.w_regime * scores["regime"]
            + oc.w_htf_bias * scores["htf"]
        )
        return round(min(1.0, total), 3)

    def _score_fvg(
        self, fvg: FairValueGap, atr: float, confluence: bool,
        df: pd.DataFrame, regime: Optional[RegimeState],
        htf_bias: int, d: int,
    ) -> float:
        oc = self.oc
        scores = {}

        # OB strength (0 if standalone FVG)
        scores["ob"] = 0.0

        # FVG width normalized (capped at 2x ATR)
        scores["fvg"] = min(1.0, (fvg.width / atr) / 2.0)

        # Confluence
        scores["conf"] = (1.0 + oc.confluence_bonus) if confluence else 0.0

        # Volume
        vol_ratio = float(df.iloc[-1].get("vol_ratio", 1.0))
        scores["vol"] = min(1.0, vol_ratio / 2.0)

        # Regime
        scores["regime"] = self._regime_score(regime)

        # HTF bias
        scores["htf"] = 1.0 if (htf_bias * d > 0) else (0.5 if htf_bias == 0 else 0.2)

        total = (
            oc.w_ob_strength * scores["ob"]
            + oc.w_fvg_width * scores["fvg"]
            + oc.w_confluence * scores["conf"]
            + oc.w_volume * scores["vol"]
            + oc.w_regime * scores["regime"]
            + oc.w_htf_bias * scores["htf"]
        )
        return round(min(1.0, total), 3)

    def _regime_score(self, regime: Optional[RegimeState]) -> float:
        if not regime:
            return 0.5
        mapping = {
            TrendRegime.TRENDING:    0.90,
            TrendRegime.RANGING:     0.60,
            TrendRegime.EXPANSION:   0.70,
            TrendRegime.COMPRESSION: 0.10,
            TrendRegime.UNKNOWN:     0.50,
        }
        return mapping.get(regime.trend, 0.5)

    # ── Signal building ──────────────────────────────────────────────

    def _build_signal(
        self, d: int, entry: float, zone_extreme: float,
        atr: float, score: float,
        sym: str, tf: str,
        regime: Optional[RegimeState], htf_bias: int,
        reason: str, df: pd.DataFrame,
    ) -> Signal:
        """Build a Signal with SL beyond zone + buffer, TPs at 1R/2R/3R."""
        sl_buf = atr * self.risk.sl_buffer_atr

        if d > 0:
            sl = zone_extreme - sl_buf
            risk_dist = entry - sl
        else:
            sl = zone_extreme + sl_buf
            risk_dist = sl - entry

        if risk_dist <= 0:
            return self._neutral(sym, tf)

        # TPs
        tp1 = entry + d * risk_dist * self.risk.tp1_r
        tp2 = entry + d * risk_dist * self.risk.tp2_r
        tp3 = entry + d * risk_dist * self.risk.tp3_r

        sig_type = SignalType.LONG if d > 0 else SignalType.SHORT
        regime_str = regime.trend.value if regime else "UNKNOWN"

        # Capture features for ML
        features = {}
        if "vol_ratio" in df.columns:
            features["vol_ratio"] = float(df.iloc[-1].get("vol_ratio", 0))
        if "rsi" in df.columns:
            features["rsi"] = float(df.iloc[-1].get("rsi", 50))
        if "adx" in df.columns:
            features["adx"] = float(df.iloc[-1].get("adx", 0))

        log.info(
            f"OBFVG SIGNAL {sym}/{tf} "
            f"{'LONG' if d > 0 else 'SHORT'} "
            f"score={score:.3f} regime={regime_str} "
            f"| {reason}"
        )

        return Signal(
            signal_type=sig_type,
            symbol=sym,
            timeframe=tf,
            strategy=self.name,
            score=score,
            entry=round(entry, 6),
            sl=round(sl, 6),
            tp1=round(tp1, 6),
            tp2=round(tp2, 6),
            tp3=round(tp3, 6),
            atr=atr,
            regime=regime_str,
            htf_bias=htf_bias,
            confirmation="ob_fvg",
            displacement=0.0,
            features=features,
            reason=reason,
        )

    # ── Helpers ──────────────────────────────────────────────────────

    def _neutral(self, sym: str, tf: str) -> Signal:
        return Signal(
            signal_type=SignalType.NEUTRAL,
            symbol=sym, timeframe=tf, strategy=self.name,
            score=0.0, entry=0, sl=0, tp1=0, tp2=0, tp3=0, atr=0,
        )
