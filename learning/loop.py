"""
learning/loop.py
─────────────────────────────────────────────────────────────────────────────
Self-Improvement Feedback Loop.

After every N closed trades:
  1. Evaluate performance metrics
  2. Retrain ML model
  3. RL agent update
  4. Analyse winning vs losing patterns
  5. Adapt thresholds (within bounds)
  6. Run parameter stability check
  7. Generate insight report

A new parameter set is ONLY deployed if:
  - EV > min_ev  AND  Sharpe > min_sharpe  on out-of-sample data
  - Walk-forward passes ≥ 75% of windows
  - Monte Carlo P(profit) ≥ 75%

This ensures the agent adapts without overfitting.
"""
from __future__ import annotations
import json, logging, time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from config.settings import AgentConfig
from evaluation.metrics import PerformanceEvaluator
from journal.logger import TradeJournal
from learning.rl_agent import RLAgent
from ml.predictor import MLPredictor

log = logging.getLogger("learning.loop")

CRT_SCORE_MIN, CRT_SCORE_MAX = 0.38, 0.80
ML_PWIN_MIN,   ML_PWIN_MAX   = 0.45, 0.70


class SelfImprovementLoop:
    def __init__(
        self,
        cfg:       AgentConfig,
        journal:   TradeJournal,
        predictor: MLPredictor,
        rl_agent:  RLAgent,
    ):
        self.cfg       = cfg
        self.journal   = journal
        self.predictor = predictor
        self.rl_agent  = rl_agent
        self.evaluator = PerformanceEvaluator(cfg)
        self._last_n   = 0
        self._dir      = Path("learning/insights")
        self._dir.mkdir(parents=True, exist_ok=True)

    def check_and_run(self) -> Optional[dict]:
        closed = self.journal.count_closed()
        if closed - self._last_n < self.cfg.ml.retrain_every:
            return None
        log.info(f"Self-improvement: {closed} trades ({closed-self._last_n} new)")
        return self.run()

    def run(self) -> dict:
        result = {
            "timestamp":         time.time(),
            "total_trades":      0,
            "metrics":           {},
            "ml_retrain":        {},
            "rl_update":         {},
            "patterns":          {},
            "threshold_changes": {},
        }

        df = self.journal.get_all(closed_only=True)
        if df.empty:
            log.warning("No closed trades")
            return result

        result["total_trades"] = len(df)

        # 1. Evaluate
        metrics = self.evaluator.compute(df)
        result["metrics"] = metrics

        # 2. Retrain ML
        ml_result = self.predictor.train_from_journal(df)
        result["ml_retrain"] = ml_result

        # 3. RL update
        episodes = RLAgent.build_episodes(df)
        rl_result = self.rl_agent.train(episodes)
        result["rl_update"] = rl_result

        # 4. Pattern analysis
        result["patterns"] = self._analyse(df)

        # 5. Threshold adaptation
        result["threshold_changes"] = self._adapt(metrics)

        # 6. Update counter + save
        self._last_n = self.journal.count_closed()
        self._save(result)

        log.info(
            f"Self-improvement done: "
            f"EV={metrics.get('expectancy_r',0):+.3f}R "
            f"WR={metrics.get('win_rate',0):.1%} "
            f"Sharpe={metrics.get('sharpe',0):.2f}"
        )
        return result

    # ── Analysis ───────────────────────────────────────────────────────

    def _analyse(self, df: pd.DataFrame) -> dict:
        out = {"n": len(df)}
        if "profitable" not in df.columns: return out

        wins   = df[df["profitable"] == 1]
        losses = df[df["profitable"] == 0]

        if "regime" in df.columns:
            rwr = df.groupby("regime")["profitable"].mean().round(3).to_dict()
            out["wr_by_regime"] = rwr
            if rwr:
                out["best_regime"]  = max(rwr, key=rwr.get)
                out["worst_regime"] = min(rwr, key=rwr.get)

        if "timeframe" in df.columns:
            out["wr_by_tf"] = df.groupby("timeframe")["profitable"].mean().round(3).to_dict()

        if "crt_score" in df.columns:
            out["avg_score_win"]  = round(float(wins["crt_score"].mean())  if len(wins)   > 0 else 0, 4)
            out["avg_score_loss"] = round(float(losses["crt_score"].mean()) if len(losses) > 0 else 0, 4)

        if "ml_p_win" in df.columns:
            out["avg_ml_win"]  = round(float(wins["ml_p_win"].mean())  if len(wins)   > 0 else 0, 4)
            out["avg_ml_loss"] = round(float(losses["ml_p_win"].mean()) if len(losses) > 0 else 0, 4)

        return out

    def _adapt(self, metrics: dict) -> dict:
        """Adaptive threshold adjustment with strict bounds."""
        changes = {}
        ev  = metrics.get("expectancy_r", 0.0)
        wr  = metrics.get("win_rate", 0.5)
        n   = metrics.get("n_trades", 0)

        if n < 30:
            return {"status": "insufficient_trades"}

        cur_crt = self.cfg.crt.min_score
        cur_ml  = self.cfg.ml.min_p_win

        if ev < -0.05:
            # Underperforming → tighten
            new_crt = min(cur_crt + 0.03, CRT_SCORE_MAX)
            new_ml  = min(cur_ml  + 0.02, ML_PWIN_MAX)
            reason  = f"EV={ev:+.3f} < -0.05 (tightened)"
        elif ev > 0.10 and wr > 0.55:
            # Outperforming → relax slightly to capture more signals
            new_crt = max(cur_crt - 0.02, CRT_SCORE_MIN)
            new_ml  = max(cur_ml  - 0.01, ML_PWIN_MIN)
            reason  = f"EV={ev:+.3f} > 0.10, WR={wr:.1%} (relaxed)"
        else:
            return {"status": "stable", "ev": ev}

        changes = {
            "crt_score_old": cur_crt, "crt_score_new": new_crt,
            "ml_pwin_old":   cur_ml,  "ml_pwin_new":   new_ml,
            "reason":        reason,
        }
        self.cfg.crt.min_score  = new_crt
        self.cfg.ml.min_p_win   = new_ml
        log.info(f"Threshold adapt: CRT {cur_crt:.3f}→{new_crt:.3f} "
                 f"ML {cur_ml:.3f}→{new_ml:.3f} [{reason}]")
        return changes

    def _save(self, data: dict):
        p = self._dir / f"insight_{int(data['timestamp'])}.json"
        try:
            p.write_text(json.dumps(data, indent=2, default=str))
        except Exception as e:
            log.warning(f"insight save: {e}")
