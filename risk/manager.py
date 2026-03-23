"""
risk/manager.py
Professional risk management: position sizing, daily limits, circuit breakers.
"""
from __future__ import annotations
import logging, time
from dataclasses import dataclass
from typing import Tuple

import numpy as np

from config.settings import AgentConfig
from strategies.crt import Signal
from regime.detector import RegimeState

log = logging.getLogger("risk.manager")


@dataclass
class RiskState:
    equity_peak:     float = 0.0
    daily_start:     float = 0.0
    daily_pnl:       float = 0.0
    consecutive_loss: int  = 0
    last_day:        int   = 0
    halted:          bool  = False
    halt_reason:     str   = ""


class RiskManager:
    def __init__(self, cfg: AgentConfig):
        self.cfg  = cfg
        self.rc   = cfg.risk
        self._s   = RiskState()

    def reset(self, equity: float):
        self._s.equity_peak = equity
        self._s.daily_start = equity
        self._s.daily_pnl   = 0.0
        log.info(f"RiskManager reset @ ${equity:.2f}")

    def update(self, equity: float):
        today = int(time.time() // 86400)
        if today != self._s.last_day:
            self._s.daily_start = equity
            self._s.daily_pnl   = 0.0
            self._s.last_day    = today
        self._s.equity_peak = max(self._s.equity_peak, equity)
        self._s.daily_pnl   = equity - self._s.daily_start

    def can_trade(self, equity: float, n_open: int) -> Tuple[bool, str]:
        """Gate check — returns (allowed, reason)."""
        self.update(equity)

        if self._s.halted:
            return False, f"HALTED: {self._s.halt_reason}"

        if n_open >= self.rc.max_positions:
            return False, f"Max positions ({self.rc.max_positions})"

        if self._s.equity_peak > 0:
            daily_dd = (self._s.daily_start - equity) / self._s.equity_peak
            if daily_dd >= self.rc.max_daily_loss:
                self._halt(f"Daily loss {daily_dd:.1%}")
                return False, f"Daily loss limit {daily_dd:.1%}"

            peak_dd = (self._s.equity_peak - equity) / self._s.equity_peak
            if peak_dd >= self.rc.max_drawdown:
                self._halt(f"Max drawdown {peak_dd:.1%}")
                return False, f"Max drawdown {peak_dd:.1%}"

        if self.rc.pause_on_3_losses and self._s.consecutive_loss >= 3:
            return False, "Paused: 3 consecutive losses — manual review required"

        return True, "ok"

    def check_volatility_circuit(self, atr: float, atr_ma: float) -> Tuple[bool, str]:
        """
        Halt if volatility spikes abnormally (price feed anomaly / flash crash).
        """
        if atr_ma <= 0: return True, "ok"
        ratio = atr / atr_ma
        if ratio > self.rc.max_vol_spike:
            msg = f"Vol spike: ATR ratio={ratio:.1f}x > {self.rc.max_vol_spike}x"
            log.warning(msg)
            return False, msg
        return True, "ok"

    def position_size(
        self,
        signal: Signal,
        equity: float,
        p_win: float = 0.55,
        regime: RegimeState = None,
    ) -> Tuple[float, float]:
        """
        Volatility-adjusted fractional Kelly sizing.

        Returns (contracts, risk_pct_used)
        """
        rc   = self.rc
        risk = signal.risk()
        if risk <= 0 or equity <= 0: return 0.0, 0.0

        # Kelly: (p×b - q) / b  where b = RR (TP2 target)
        rr     = rc.tp2_r
        p_loss = 1.0 - p_win
        kelly  = (p_win * rr - p_loss) / rr

        # Fractional Kelly with hard bounds
        risk_pct = float(np.clip(kelly * rc.kelly_fraction, rc.kelly_min, rc.kelly_max))

        # Regime scalar — EXPANSION/COMPRESSION → smaller size
        if regime:
            risk_pct *= regime.size_scalar()

        size = (equity * risk_pct) / risk
        log.debug(
            f"Size: kelly={kelly:.3f} frac={risk_pct:.3%} "
            f"risk=${equity*risk_pct:.2f} size={size:.4f}"
        )
        return round(size, 4), round(risk_pct, 6)

    def record_close(self, pnl: float, equity: float):
        self._s.daily_pnl += pnl
        self._s.equity_peak = max(self._s.equity_peak, equity)
        if pnl < 0:
            self._s.consecutive_loss += 1
        else:
            self._s.consecutive_loss = 0

    def resume(self):
        self._s.halted           = False
        self._s.halt_reason      = ""
        self._s.consecutive_loss = 0
        log.info("RiskManager: manually resumed")

    def _halt(self, reason: str):
        self._s.halted      = True
        self._s.halt_reason = reason
        log.critical(f"RISK HALT: {reason}")

    def summary(self, equity: float) -> dict:
        peak_dd  = ((self._s.equity_peak - equity) / self._s.equity_peak
                    if self._s.equity_peak > 0 else 0)
        daily_dd = ((self._s.daily_start - equity) / self._s.equity_peak
                    if self._s.equity_peak > 0 else 0)
        return {
            "equity":       round(equity, 2),
            "peak":         round(self._s.equity_peak, 2),
            "daily_pnl":    round(self._s.daily_pnl, 2),
            "peak_dd":      round(peak_dd, 4),
            "daily_dd":     round(daily_dd, 4),
            "consec_loss":  self._s.consecutive_loss,
            "halted":       self._s.halted,
        }
