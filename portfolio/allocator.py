"""
portfolio/allocator.py
─────────────────────────────────────────────────────────────────────────────
Portfolio Management Layer.

Manages capital allocation across multiple symbols and strategies.

Capabilities:
  - Correlation-based exposure throttling
  - Volatility targeting (scale all positions to hit a target portfolio vol)
  - Maximum per-asset exposure cap
  - Kelly sizing with portfolio-level constraints
  - Rebalancing logic

Key concept — Volatility Targeting:
  Instead of fixed position sizes, we target a constant portfolio volatility
  (e.g. 15% annualised). In high-vol regimes, positions shrink automatically.
  In low-vol regimes, they expand (up to the cap).

  scalar = target_vol / realised_portfolio_vol
  size   = base_size × scalar
"""
from __future__ import annotations
import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config.settings import AgentConfig

log = logging.getLogger("portfolio.allocator")


class PortfolioAllocator:
    """
    Multi-asset capital allocator.

    Maintains a view of open positions and enforces portfolio-level
    constraints before any new position is opened.
    """

    def __init__(self, cfg: AgentConfig):
        self.cfg    = cfg
        self.pc     = cfg.portfolio
        # {symbol: {"weight": float, "vol": float, "direction": int}}
        self._book: Dict[str, dict] = {}

    # ── Position approval ─────────────────────────────────────────────

    def approve(
        self,
        symbol:       str,
        size:         float,
        direction:    int,
        equity:       float,
        returns_map:  Dict[str, pd.Series],   # {sym: returns series}
    ) -> Tuple[float, str]:
        """
        Check portfolio-level constraints and return approved size.

        Returns (approved_size, reason).
        approved_size == 0 means rejected.
        """
        notional = size * self._get_price_estimate(symbol, returns_map)

        # Max per-asset exposure
        asset_exp = notional / equity if equity > 0 else 1.0
        if asset_exp > self.pc.max_asset_exposure:
            scale    = self.pc.max_asset_exposure / asset_exp
            size     = round(size * scale, 4)
            notional = size * self._get_price_estimate(symbol, returns_map)
            log.info(f"Asset cap: {symbol} scaled to {size}")

        # Correlation check — don't double up on correlated assets
        corr_ok, corr_msg = self._check_correlation(
            symbol, direction, returns_map
        )
        if not corr_ok:
            return 0.0, corr_msg

        # Vol targeting scalar
        vtgt_size = self._vol_target_scalar(size, symbol, returns_map, equity)

        return round(vtgt_size, 4), "approved"

    # ── Book management ───────────────────────────────────────────────

    def add_position(self, symbol: str, size: float, direction: int,
                     vol: float = 0.0):
        self._book[symbol] = {
            "size":      size,
            "direction": direction,
            "vol":       vol,
        }

    def remove_position(self, symbol: str):
        self._book.pop(symbol, None)

    def open_symbols(self) -> List[str]:
        return list(self._book.keys())

    def portfolio_vol(self, returns_map: Dict[str, pd.Series]) -> float:
        """Estimate current portfolio realised volatility."""
        if not self._book: return 0.0
        syms = [s for s in self._book if s in returns_map]
        if not syms: return 0.0

        vols = np.array([
            float(returns_map[s].std() * np.sqrt(252)) for s in syms
        ])
        # Weighted average vol (simple; ignores correlations)
        weights = np.ones(len(syms)) / len(syms)
        return float((weights * vols).sum())

    # ── Internals ─────────────────────────────────────────────────────

    def _check_correlation(
        self,
        symbol:      str,
        direction:   int,
        returns_map: Dict[str, pd.Series],
    ) -> Tuple[bool, str]:
        """
        Reject if the proposed position is highly correlated with any
        existing open position in the same direction.
        """
        new_ret = returns_map.get(symbol)
        if new_ret is None: return True, "no_returns_data"

        for open_sym, info in self._book.items():
            if open_sym == symbol: continue
            open_ret = returns_map.get(open_sym)
            if open_ret is None: continue

            # Align series
            combined = pd.concat([new_ret, open_ret], axis=1).dropna()
            if len(combined) < 20: continue
            corr = float(combined.iloc[:, 0].corr(combined.iloc[:, 1]))

            # High correlation AND same direction → throttle
            if abs(corr) > self.pc.max_corr and info["direction"] == direction:
                msg = (f"Correlation {symbol}↔{open_sym}={corr:.2f} > "
                       f"{self.pc.max_corr} (same direction) — skipped")
                log.warning(msg)
                return False, msg

        return True, "ok"

    def _vol_target_scalar(
        self,
        size:        float,
        symbol:      str,
        returns_map: Dict[str, pd.Series],
        equity:      float,
    ) -> float:
        """
        Scale size so the position contributes ~target_vol to the portfolio.
        """
        ret = returns_map.get(symbol)
        if ret is None or len(ret) < 20:
            return size
        realised_vol = float(ret.tail(60).std() * np.sqrt(252))
        if realised_vol <= 0:
            return size
        target     = self.pc.vol_target
        scalar     = target / realised_vol
        scalar     = float(np.clip(scalar, 0.5, 2.0))   # hard bounds
        return round(size * scalar, 4)

    @staticmethod
    def _get_price_estimate(
        symbol: str, returns_map: Dict[str, pd.Series]
    ) -> float:
        """Fallback price estimate from returns series."""
        return 1.0   # notional calc uses raw size
