"""
backtesting/montecarlo.py
─────────────────────────────────────────────────────────────────────────────
Monte Carlo Robustness Simulation.

Three randomisation tests:
  1. Trade order shuffle   — does sequence matter? (should not)
  2. Slippage randomisation — random slippage per trade (latency model)
  3. Return bootstrap      — resample trade P&L to get confidence intervals

A strategy is robust if:
  - 95th percentile of MC runs stays profitable (positive EV)
  - Worst-case 5% tail has Sharpe > 0

Output:
  {
    "ev_5pct"     : worst-case EV at 5% confidence
    "ev_median"   : median EV across all runs
    "ev_95pct"    : best-case EV at 95% confidence
    "sharpe_5pct" : worst-case Sharpe at 5%
    "prob_positive": fraction of runs with positive EV
    "robust"      : True if meets threshold
  }
"""
from __future__ import annotations
import logging
from typing import List, Tuple

import numpy as np
import pandas as pd

from config.settings import AgentConfig
from evaluation.metrics import PerformanceEvaluator

log = logging.getLogger("backtesting.montecarlo")


class MonteCarloSimulator:
    def __init__(self, cfg: AgentConfig):
        self.cfg       = cfg
        self.bc        = cfg.backtest
        self.evaluator = PerformanceEvaluator(cfg)

    def run(
        self,
        trade_pnl_r: List[float],
        initial_equity: float = 10_000.0,
        n_runs: int = None,
    ) -> dict:
        """
        Run Monte Carlo simulation on a list of trade P&L (in R).

        Args:
            trade_pnl_r    : list/array of per-trade P&L in R multiples
            initial_equity : starting capital for drawdown calculation
            n_runs         : override MC run count from config

        Returns:
            dict with confidence intervals and robust verdict
        """
        runs    = n_runs or self.bc.mc_runs
        pnl_r   = np.array(trade_pnl_r, dtype=float)

        if len(pnl_r) < 10:
            return {"status": "insufficient_trades", "robust": False}

        log.info(f"Monte Carlo: {runs} runs on {len(pnl_r)} trades")

        ev_list     = []
        sharpe_list = []
        mdd_list    = []

        rng = np.random.default_rng(seed=42)
        for _ in range(runs):
            # Bootstrap with replacement + random slippage
            sample  = rng.choice(pnl_r, size=len(pnl_r), replace=True)
            slippage = rng.uniform(-0.05, 0.05, size=len(pnl_r))  # ±0.05R random slip
            sample  = sample + slippage

            ev_list.append(float(sample.mean()))
            sharpe_list.append(self._sharpe(sample))
            eq = initial_equity + np.cumsum(sample * (initial_equity * 0.01))
            mdd_list.append(self._max_dd(eq))

        ev_arr     = np.array(ev_list)
        sharpe_arr = np.array(sharpe_list)
        mdd_arr    = np.array(mdd_list)

        ci = self.bc.mc_confidence
        lo = (1.0 - ci) / 2
        hi = 1.0 - lo

        results = {
            "status":        "ok",
            "n_runs":        runs,
            "n_trades":      len(pnl_r),
            # EV distribution
            "ev_mean":       round(float(ev_arr.mean()), 4),
            "ev_median":     round(float(np.median(ev_arr)), 4),
            f"ev_{int(lo*100)}pct": round(float(np.quantile(ev_arr, lo)), 4),
            f"ev_{int(hi*100)}pct": round(float(np.quantile(ev_arr, hi)), 4),
            # Sharpe distribution
            "sharpe_mean":   round(float(sharpe_arr.mean()), 3),
            "sharpe_5pct":   round(float(np.quantile(sharpe_arr, 0.05)), 3),
            "sharpe_95pct":  round(float(np.quantile(sharpe_arr, 0.95)), 3),
            # Drawdown
            "mdd_worst":     round(float(mdd_arr.min()), 4),
            "mdd_median":    round(float(np.median(mdd_arr)), 4),
            # Probability of profit
            "prob_positive": round(float((ev_arr > 0).mean()), 3),
        }

        # Robustness criterion: ≥ 75% of runs profitable AND 5%tile EV > -0.02R
        ev_lo_key = f"ev_{int(lo*100)}pct"
        robust = (
            results["prob_positive"] >= 0.75 and
            results.get(ev_lo_key, -1) > -0.02 and
            results["sharpe_5pct"] > 0
        )
        results["robust"] = robust

        log.info(
            f"MC result: P(profit)={results['prob_positive']:.1%} "
            f"EV_median={results['ev_median']:+.4f}R "
            f"Sharpe_5pct={results['sharpe_5pct']:.2f} "
            f"ROBUST={'YES' if robust else 'NO'}"
        )
        return results

    # ── Parameter sensitivity ─────────────────────────────────────────

    def param_sensitivity(
        self,
        base_ev:    float,
        param_evs:  List[Tuple[str, float]],
    ) -> dict:
        """
        Check if small parameter changes destroy profitability.
        param_evs: [(param_description, ev_with_this_param)]

        Robust if no single parameter change drops EV by > stability_delta.
        """
        delta    = self.cfg.evolution.stability_delta
        failures = []
        for name, ev in param_evs:
            drop = base_ev - ev
            if drop > delta:
                failures.append({
                    "param":    name,
                    "base_ev":  round(base_ev, 4),
                    "variant_ev": round(ev, 4),
                    "drop":     round(drop, 4),
                })

        stable = len(failures) == 0
        log.info(
            f"Param sensitivity: {len(failures)} failures "
            f"(delta={delta}) STABLE={'YES' if stable else 'NO'}"
        )
        return {
            "base_ev":    base_ev,
            "stable":     stable,
            "n_failures": len(failures),
            "failures":   failures,
        }

    @staticmethod
    def _sharpe(pnl: np.ndarray) -> float:
        if len(pnl) < 2: return 0.0
        s = pnl.std()
        return float(pnl.mean() / s * np.sqrt(252)) if s > 0 else 0.0

    @staticmethod
    def _max_dd(eq: np.ndarray) -> float:
        peak = np.maximum.accumulate(eq)
        dd   = (eq - peak) / np.where(peak > 0, peak, 1)
        return float(dd.min())
