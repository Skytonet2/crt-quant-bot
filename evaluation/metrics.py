"""
evaluation/metrics.py
─────────────────────────────────────────────────────────────────────────────
Professional performance evaluation engine.

Metrics computed:
  win_rate, avg_win_r, avg_loss_r, expectancy (EV), profit_factor,
  max_drawdown, sharpe_ratio, sortino_ratio, calmar_ratio,
  ulcer_index, trade_distribution_stability

Robustness thresholds — strategy MUST pass all to be deployable:
  EV ≥ min_ev, Sharpe ≥ min_sharpe, n_trades ≥ min_trades, PF ≥ 1.1
"""
from __future__ import annotations
import logging
import numpy as np
import pandas as pd
from config.settings import AgentConfig

log = logging.getLogger("evaluation.metrics")


class PerformanceEvaluator:

    def __init__(self, cfg: AgentConfig):
        self.cfg = cfg
        self.bc  = cfg.backtest

    def compute(self, df: pd.DataFrame, initial_equity: float = 10_000.0) -> dict:
        if df is None or df.empty or "pnl_r" not in df.columns:
            return {"status": "no_data", "n_trades": 0}
        df = df.dropna(subset=["pnl_r", "pnl_usd"]).copy()
        if len(df) == 0:
            return {"status": "empty", "n_trades": 0}

        pnl_r   = df["pnl_r"].values.astype(float)
        pnl_usd = df["pnl_usd"].values.astype(float)
        wins    = pnl_usd > 0
        losses  = ~wins
        n       = len(df)

        wr      = wins.mean()
        lr      = 1 - wr
        avg_w   = float(pnl_r[wins].mean())   if wins.any()   else 0.0
        avg_l   = float(abs(pnl_r[losses].mean())) if losses.any() else 0.0
        ev      = wr * avg_w - lr * avg_l

        gp      = float(pnl_usd[wins].sum())   if wins.any()   else 0.0
        gl      = float(abs(pnl_usd[losses].sum())) if losses.any() else 1e-6
        pf      = gp / gl

        eq_curve = initial_equity + np.cumsum(pnl_usd)
        mdd      = self._max_dd(eq_curve)
        sharpe   = self._sharpe(pnl_r)
        sortino  = self._sortino(pnl_r)
        calmar   = ((eq_curve[-1]-initial_equity)/initial_equity) / max(abs(mdd), 1e-6)
        ulcer    = self._ulcer_index(eq_curve)
        stab     = self._stability(pnl_r)

        by_strat = {}
        if "strategy" in df.columns:
            for strat, g in df.groupby("strategy"):
                w  = (g["pnl_usd"]>0).mean()
                ew = float(g.loc[g["pnl_r"]>0, "pnl_r"].mean() or 0)
                el = float(abs(g.loc[g["pnl_r"]<=0, "pnl_r"].mean() or 0))
                by_strat[str(strat)] = {
                    "n":  len(g),
                    "wr": round(float(w), 4),
                    "ev": round(float(w*ew - (1-w)*el), 4),
                }

        m = {
            "status":          "ok",
            "n_trades":        n,
            "n_wins":          int(wins.sum()),
            "n_losses":        int(losses.sum()),
            "win_rate":        round(float(wr),   4),
            "avg_win_r":       round(avg_w,       4),
            "avg_loss_r":      round(avg_l,       4),
            "expectancy_r":    round(ev,          4),
            "profit_factor":   round(pf,          3),
            "max_drawdown":    round(float(mdd),  4),
            "sharpe":          round(sharpe,      3),
            "sortino":         round(sortino,     3),
            "calmar":          round(calmar,      3),
            "ulcer_index":     round(ulcer,       4),
            "stability":       round(stab,        4),
            "total_pnl":       round(float(pnl_usd.sum()), 2),
            "total_return_pct":round(((eq_curve[-1]-initial_equity)/initial_equity)*100, 2),
            "best_trade_r":    round(float(pnl_r.max()), 4),
            "worst_trade_r":   round(float(pnl_r.min()), 4),
            "by_strategy":     by_strat,
        }
        if "duration_mins" in df.columns:
            m["avg_duration_min"] = round(float(df["duration_mins"].mean()), 1)

        self._log(m)
        return m

    def is_deployable(self, m: dict) -> Tuple[bool, List[str]]:
        """Returns (deployable: bool, failures: list of reasons)."""
        bc   = self.bc
        fails = []
        if m.get("status") != "ok":            fails.append("no_data")
        if m.get("n_trades", 0) < bc.min_trades:
            fails.append(f"trades {m.get('n_trades',0)} < {bc.min_trades}")
        if m.get("expectancy_r", 0) < bc.min_ev:
            fails.append(f"EV {m.get('expectancy_r',0):.4f} < {bc.min_ev}")
        if m.get("sharpe", 0) < bc.min_sharpe:
            fails.append(f"Sharpe {m.get('sharpe',0):.2f} < {bc.min_sharpe}")
        if m.get("profit_factor", 0) < 1.1:
            fails.append(f"PF {m.get('profit_factor',0):.2f} < 1.1")
        return len(fails) == 0, fails

    # ── Stats ─────────────────────────────────────────────────────────

    @staticmethod
    def _max_dd(eq: np.ndarray) -> float:
        peak = np.maximum.accumulate(eq)
        dd   = (eq - peak) / np.where(peak > 0, peak, 1)
        return float(dd.min())

    @staticmethod
    def _sharpe(pnl_r: np.ndarray, rf: float = 0.0) -> float:
        if len(pnl_r) < 2: return 0.0
        e = pnl_r - rf/252; s = e.std()
        return float(e.mean()/s * np.sqrt(252)) if s > 0 else 0.0

    @staticmethod
    def _sortino(pnl_r: np.ndarray, rf: float = 0.0) -> float:
        if len(pnl_r) < 2: return 0.0
        dn = pnl_r[pnl_r < 0]; s = dn.std()
        if len(dn) == 0: return 99.0
        return float((pnl_r.mean() - rf/252) / s * np.sqrt(252)) if s > 0 else 0.0

    @staticmethod
    def _ulcer_index(eq: np.ndarray) -> float:
        """Ulcer Index: RMS of percentage drawdowns. Lower = smoother equity."""
        if len(eq) < 2: return 0.0
        peak = np.maximum.accumulate(eq)
        dd_pct = ((eq - peak) / np.where(peak > 0, peak, 1)) * 100
        return float(np.sqrt(np.mean(dd_pct ** 2)))

    @staticmethod
    def _stability(pnl_r: np.ndarray) -> float:
        """
        Trade distribution stability: fraction of windows with positive mean.
        Splits trade sequence into 5 equal chunks; counts chunks with EV > 0.
        Score = 1.0 means all 5 sub-periods profitable.
        """
        if len(pnl_r) < 10: return 0.5
        n       = len(pnl_r)
        k       = 5
        chunks  = np.array_split(pnl_r, k)
        pos     = sum(1 for c in chunks if len(c) > 0 and c.mean() > 0)
        return float(pos / k)

    @staticmethod
    def _log(m: dict):
        log.info(
            f"Performance N={m['n_trades']} WR={m['win_rate']:.1%} "
            f"EV={m['expectancy_r']:+.3f}R PF={m['profit_factor']:.2f} "
            f"MDD={m['max_drawdown']:.1%} Sharpe={m['sharpe']:.2f} "
            f"Ulcer={m['ulcer_index']:.2f} Stab={m['stability']:.2f}"
        )


# Fix missing import
from typing import Tuple, List
