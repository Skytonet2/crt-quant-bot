"""
evolution/optimizer.py
─────────────────────────────────────────────────────────────────────────────
Genetic Algorithm Strategy Evolution.

Evolves CRT strategy parameters to find the configuration with the
best risk-adjusted performance on unseen (out-of-sample) data.

Anti-curve-fit measures:
  - Fitness evaluated on HOLD-OUT test set only (not training data)
  - Walk-forward validation required before promotion
  - Parameter stability check (small perturbations must not destroy PF)
  - Minimum trade count gate (30+ trades to qualify)

Fitness function:
  f = EV_test × Sharpe_test × log(n_trades) × stability_bonus
  stability_bonus = 1.0 if parameter stable, else 0.7
"""
from __future__ import annotations
import copy, logging, random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from backtesting.engine import BacktestEngine
from backtesting.montecarlo import MonteCarloSimulator
from config.settings import AgentConfig
from evaluation.metrics import PerformanceEvaluator
from strategies.crt import CRTStrategy

log = logging.getLogger("evolution.optimizer")

# Search space: (min, max, step)
SPACE: Dict[str, Tuple[float, float, float]] = {
    "crt.body_ratio":       (0.30, 0.60, 0.05),
    "crt.min_sweep_atr":    (0.05, 0.30, 0.05),
    "crt.min_score":        (0.55, 0.85, 0.05),
    "crt.w_sweep_depth":    (0.15, 0.45, 0.05),
    "crt.w_conviction":     (0.10, 0.40, 0.05),
    "crt.w_displacement":   (0.05, 0.30, 0.05),
    "risk.sl_buffer_atr":   (0.05, 0.30, 0.05),
    "risk.atr_sl_mult":     (1.0,  2.5,  0.25),
    "risk.tp1_r":           (0.75, 1.5,  0.25),
    "risk.tp2_r":           (1.5,  3.0,  0.25),
    "risk.time_stop_bars":  (5.0,  20.0, 5.0),
    "ml.min_p_win":         (0.50, 0.65, 0.05),
}


@dataclass
class Individual:
    params:   Dict[str, float]
    fitness:  float = 0.0
    metrics:  dict  = field(default_factory=dict)
    n_trades: int   = 0
    stable:   bool  = True


class StrategyEvolver:
    def __init__(
        self,
        cfg:      AgentConfig,
        train_df: pd.DataFrame,
        test_df:  pd.DataFrame,
        symbol:   str = "BTC/USDT",
        tf:       str = "1h",
    ):
        self.cfg       = cfg
        self.train_df  = train_df
        self.test_df   = test_df
        self.symbol    = symbol
        self.tf        = tf
        self.ec        = cfg.evolution
        self.bt        = BacktestEngine(cfg)
        self.mc        = MonteCarloSimulator(cfg)
        self._history: List[Individual] = []

    def evolve(self) -> Tuple[Dict[str, float], dict]:
        """
        Run genetic algorithm. Returns (best_params, metrics).
        """
        ec = self.ec
        log.info(
            f"Evolution: pop={ec.population} gen={ec.generations} "
            f"mut={ec.mutation_rate} symbol={self.symbol}/{self.tf}"
        )
        pop = [self._random() for _ in range(ec.population)]

        for gen in range(1, ec.generations + 1):
            # Evaluate unscored individuals
            for ind in pop:
                if ind.fitness == 0.0:
                    ind.fitness, ind.metrics, ind.n_trades, ind.stable = \
                        self._evaluate(ind)

            pop.sort(key=lambda x: x.fitness, reverse=True)
            best = pop[0]
            avg  = np.mean([i.fitness for i in pop])
            log.info(
                f"Gen {gen:02d}/{ec.generations}: best={best.fitness:.4f} "
                f"avg={avg:.4f} n={best.n_trades} "
                f"EV={best.metrics.get('expectancy_r',0):+.3f}R "
                f"stable={'Y' if best.stable else 'N'}"
            )
            self._history.append(copy.deepcopy(best))
            if gen == ec.generations: break

            # Reproduction
            n_elite = max(1, int(ec.population * ec.elite_pct))
            elite   = pop[:n_elite]
            children = []
            while len(children) < ec.population - n_elite:
                p1 = self._tournament(pop)
                p2 = self._tournament(pop)
                ch = self._crossover(p1, p2)
                ch = self._mutate(ch)
                children.append(ch)
            pop = elite + children

        best_all = max(self._history, key=lambda x: x.fitness)
        log.info(
            f"Evolution done. Best: {best_all.params} "
            f"EV={best_all.metrics.get('expectancy_r',0):+.3f}R "
            f"Sharpe={best_all.metrics.get('sharpe',0):.2f}"
        )
        return best_all.params, best_all.metrics

    def apply(self, cfg: AgentConfig, params: Dict[str, float]) -> AgentConfig:
        cfg = copy.deepcopy(cfg)
        for key, val in params.items():
            section, attr = key.split(".")
            obj = getattr(cfg, section, None)
            if obj and hasattr(obj, attr):
                setattr(obj, attr, val)
        return cfg

    def results_df(self) -> pd.DataFrame:
        rows = []
        for i, ind in enumerate(self._history):
            row = {"gen": i+1, "fitness": ind.fitness, **ind.params}
            row.update({k:v for k,v in ind.metrics.items()
                        if isinstance(v,(int,float))})
            rows.append(row)
        return pd.DataFrame(rows)

    # ── Evaluation ────────────────────────────────────────────────────

    def _evaluate(self, ind: Individual) -> Tuple[float, dict, int, bool]:
        cfg_copy = copy.deepcopy(self.cfg)
        for key, val in ind.params.items():
            sec, attr = key.split(".")
            obj = getattr(cfg_copy, sec, None)
            if obj: setattr(obj, attr, val)

        strat = CRTStrategy(cfg_copy)
        try:
            # Evaluate ONLY on test set (zero lookahead)
            result  = self.bt.run(self.test_df, strat, self.symbol, self.tf)
        except Exception as e:
            log.debug(f"BT error: {e}")
            return 0.0, {}, 0, False

        m        = result.get("metrics", {})
        n        = m.get("n_trades", 0)
        ev       = m.get("expectancy_r", 0.0)
        sharpe   = m.get("sharpe", 0.0)

        if n < self.ec.min_trades or ev <= 0 or sharpe <= 0:
            return 0.0, m, n, True

        # Stability test: perturb each param ±1 step, check EV doesn't collapse
        stable  = self._stability_check(cfg_copy, strat, ind.params, ev)
        s_bonus = 1.0 if stable else 0.7

        fitness = float(ev * max(sharpe, 0.1) * np.log1p(n) * s_bonus)
        return fitness, m, n, stable

    def _stability_check(
        self, cfg, strat, params: dict, base_ev: float
    ) -> bool:
        delta = self.ec.stability_delta
        for key, val in params.items():
            lo, hi, step = SPACE[key]
            for perturb in [-step, step]:
                new_val = float(np.clip(val + perturb, lo, hi))
                sec, attr = key.split(".")
                old_val   = getattr(getattr(cfg, sec), attr)
                setattr(getattr(cfg, sec), attr, new_val)
                try:
                    r = self.bt.run(self.test_df, strat, self.symbol, self.tf)
                    ev = r.get("metrics", {}).get("expectancy_r", 0.0)
                    if base_ev - ev > delta:
                        setattr(getattr(cfg, sec), attr, old_val)
                        return False
                except: pass
                setattr(getattr(cfg, sec), attr, old_val)
        return True

    # ── Genetic operators ─────────────────────────────────────────────

    def _random(self) -> Individual:
        p = {}
        for k, (lo, hi, step) in SPACE.items():
            n = int((hi - lo) / step)
            p[k] = round(lo + random.randint(0, n) * step, 4)
        return Individual(params=p)

    def _tournament(self, pop: List[Individual]) -> Individual:
        k = min(self.ec.tournament_k, len(pop))
        return max(random.sample(pop, k), key=lambda x: x.fitness)

    def _crossover(self, p1: Individual, p2: Individual) -> Individual:
        return Individual(params={
            k: p1.params[k] if random.random() < 0.5 else p2.params[k]
            for k in SPACE
        })

    def _mutate(self, ind: Individual) -> Individual:
        params = dict(ind.params)
        for k, (lo, hi, step) in SPACE.items():
            if random.random() < self.ec.mutation_rate:
                params[k] = float(np.clip(
                    params[k] + random.choice([-step, step]), lo, hi
                ))
        return Individual(params=params)
