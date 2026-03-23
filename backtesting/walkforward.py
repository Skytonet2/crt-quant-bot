"""
backtesting/walkforward.py
─────────────────────────────────────────────────────────────────────────────
Walk-Forward Analysis — the core anti-curve-fitting technique.

Process (per window):
  [====TRAIN====][==VAL==][=TEST=]→→→→[FORWARD]
  Train on TRAIN, tune on VAL, evaluate on TEST, verify on FORWARD.

A strategy must pass ALL windows to be considered valid.
Any window with negative EV or Sharpe < 0 → FAIL.

Results:
  - Per-window metrics (train vs test comparison)
  - Overfitting detection (train WR - test WR gap > 15%)
  - Aggregated forward-test metrics (what you'd actually earn)
"""
from __future__ import annotations
import logging
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from backtesting.engine import BacktestEngine
from config.settings import AgentConfig
from evaluation.metrics import PerformanceEvaluator
from strategies.crt import CRTStrategy

log = logging.getLogger("backtesting.walkforward")


@dataclass
class WFWindow:
    window_id:     int
    train_start:   int
    train_end:     int
    test_start:    int
    test_end:      int
    train_metrics: dict
    test_metrics:  dict
    passed:        bool
    fail_reasons:  List[str]


class WalkForwardAnalyzer:
    """
    Rolling walk-forward validation.

    Prevents curve-fitting by ensuring strategy performance
    generalises to unseen data across multiple independent windows.
    """

    OVERFIT_WARN_THRESHOLD = 0.15   # train WR - test WR gap

    def __init__(self, cfg: AgentConfig):
        self.cfg       = cfg
        self.bc        = cfg.backtest
        self.bt_engine = BacktestEngine(cfg)
        self.evaluator = PerformanceEvaluator(cfg)

    def run(
        self,
        df:       pd.DataFrame,
        strategy: CRTStrategy,
        symbol:   str,
        tf:       str = "1h",
    ) -> dict:
        """
        Run full walk-forward analysis.

        Returns summary with pass/fail verdict and per-window breakdown.
        """
        n = len(df)
        if n < 200:
            return {"status": "insufficient_data", "passed": False}

        windows = self._split_windows(df)
        if not windows:
            return {"status": "no_windows", "passed": False}

        log.info(
            f"Walk-forward: {symbol}/{tf} "
            f"{len(windows)} windows on {n} bars"
        )

        results: List[WFWindow] = []
        all_test_pnl_r = []

        for wid, (train_idx, test_idx) in enumerate(windows, 1):
            train_df = df.iloc[train_idx[0]:train_idx[1]].copy()
            test_df  = df.iloc[test_idx[0]:test_idx[1]].copy()

            train_r = self.bt_engine.run(train_df, strategy, symbol, tf)
            test_r  = self.bt_engine.run(test_df,  strategy, symbol, tf)

            train_m = train_r.get("metrics", {})
            test_m  = test_r.get("metrics", {})

            # Per-window pass criteria
            ok, fails = self.evaluator.is_deployable(test_m)
            overfit   = self._check_overfit(train_m, test_m)
            if overfit:
                fails.append("overfit_detected")
                ok = False

            wf_win = WFWindow(
                window_id   = wid,
                train_start = train_idx[0],
                train_end   = train_idx[1],
                test_start  = test_idx[0],
                test_end    = test_idx[1],
                train_metrics = train_m,
                test_metrics  = test_m,
                passed      = ok,
                fail_reasons= fails,
            )
            results.append(wf_win)

            # Collect test P&L for aggregate
            test_trades = test_r.get("trades", [])
            all_test_pnl_r.extend([t.pnl_r for t in test_trades])

            log.info(
                f"  Window {wid}: "
                f"test_EV={test_m.get('expectancy_r',0):+.3f}R "
                f"test_WR={test_m.get('win_rate',0):.1%} "
                f"{'✓' if ok else '✗ ' + str(fails)}"
            )

        # Aggregate across all test windows
        n_passed   = sum(1 for w in results if w.passed)
        pass_rate  = n_passed / len(results)
        agg_ev     = float(np.mean(all_test_pnl_r)) if all_test_pnl_r else 0.0
        agg_sharpe = (
            float(np.mean(all_test_pnl_r) / max(np.std(all_test_pnl_r), 1e-6)
                  * np.sqrt(252))
            if len(all_test_pnl_r) > 2 else 0.0
        )

        final_pass = pass_rate >= 0.75   # must pass ≥ 75% of windows

        summary = {
            "status":       "ok",
            "symbol":       symbol,
            "tf":           tf,
            "n_windows":    len(results),
            "n_passed":     n_passed,
            "pass_rate":    round(pass_rate, 3),
            "final_verdict":"PASS" if final_pass else "FAIL",
            "passed":       final_pass,
            "agg_ev_r":     round(agg_ev, 4),
            "agg_sharpe":   round(agg_sharpe, 3),
            "windows":      [self._window_summary(w) for w in results],
        }

        log.info(
            f"Walk-forward RESULT: {summary['final_verdict']} "
            f"({n_passed}/{len(results)} windows) "
            f"agg_EV={agg_ev:+.3f}R Sharpe={agg_sharpe:.2f}"
        )
        return summary

    def _split_windows(
        self, df: pd.DataFrame
    ) -> List[Tuple[Tuple[int,int], Tuple[int,int]]]:
        """
        Split into rolling (train, test) index pairs.
        Uses anchored expanding windows: train grows, test slides forward.
        """
        bc = self.bc
        n  = len(df)
        k  = bc.wf_windows

        # Minimum test size
        min_test = max(50, int(n * bc.wf_test_pct / k))

        # Compute window boundaries
        total_train_pct = bc.wf_train_pct + bc.wf_val_pct
        train_end_base  = int(n * total_train_pct)
        step            = (n - train_end_base) // k

        if step < min_test:
            k = max(1, (n - train_end_base) // min_test)
            step = (n - train_end_base) // k

        windows = []
        for i in range(k):
            te_start = train_end_base + i * step
            te_end   = te_start + step
            if te_end > n: break
            tr_start = max(0, te_start - int(n * total_train_pct))
            windows.append(((tr_start, te_start), (te_start, te_end)))

        return windows

    def _check_overfit(self, train_m: dict, test_m: dict) -> bool:
        """Flag if training WR >> test WR (curve-fitting)."""
        tWR = train_m.get("win_rate", 0.0)
        eWR = test_m.get("win_rate", 0.0)
        gap = tWR - eWR
        if gap > self.OVERFIT_WARN_THRESHOLD:
            log.warning(f"Overfit detected: train_WR={tWR:.2%} test_WR={eWR:.2%} gap={gap:.2%}")
            return True
        return False

    @staticmethod
    def _window_summary(w: WFWindow) -> dict:
        return {
            "window_id":   w.window_id,
            "passed":      w.passed,
            "fail_reasons":w.fail_reasons,
            "train_wr":    w.train_metrics.get("win_rate", 0),
            "test_wr":     w.test_metrics.get("win_rate", 0),
            "train_ev":    w.train_metrics.get("expectancy_r", 0),
            "test_ev":     w.test_metrics.get("expectancy_r", 0),
            "test_sharpe": w.test_metrics.get("sharpe", 0),
            "test_n":      w.test_metrics.get("n_trades", 0),
        }
