"""
learning/rl_agent.py
─────────────────────────────────────────────────────────────────────────────
Reinforcement Learning Agent — trading decision optimizer.

Uses Stable-Baselines3 PPO to learn position management policies.

Role: NOT the signal generator. The RL agent learns WHEN to:
  - Enter (given a CRT signal, should we actually trade?)
  - Size (how aggressive?)
  - Exit early (given P&L trajectory, should we close before TP?)

Reward function:
  r = pnl_r - drawdown_penalty × dd_pct - vol_penalty × vol

Environment observation:
  [pnl_r, drawdown, time_in_trade, rsi, vol_ratio, regime, atr_ratio,
   ema_trend, sweep_score, ml_p_win, ai_confidence]

Actions (discrete):
  0 = hold
  1 = close (take profit now)
  2 = close (cut loss now)
"""
from __future__ import annotations
import logging
from pathlib import Path
from typing import Optional, List

import numpy as np
import pandas as pd

from config.settings import AgentConfig

log = logging.getLogger("learning.rl_agent")

try:
    import gymnasium as gym
    from gymnasium import spaces
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_checker import check_env
    HAS_SB3 = True
except ImportError:
    HAS_SB3 = False
    log.warning("stable-baselines3 not installed — RL agent disabled")


class TradingEnv(gym.Env if HAS_SB3 else object):
    """
    Custom gymnasium environment simulating the trade management problem.

    Each episode = one trade from entry to exit.
    The agent decides at each bar whether to hold, take profit, or cut.
    """
    metadata = {"render_modes": []}

    OBS_DIM = 12   # observation vector size

    def __init__(self, episodes: List[dict], cfg: AgentConfig):
        """
        Args:
            episodes: list of dicts with trade history data.
                      Each dict: {bars: [{obs_vec, pnl_r, drawdown}], outcome_r: float}
        """
        if not HAS_SB3:
            return
        super().__init__()
        self.episodes   = episodes
        self.cfg        = cfg
        self.rc         = cfg.rl
        self.ep_idx     = 0
        self.step_idx   = 0
        self.current_ep = None

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(self.OBS_DIM,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(3)   # 0=hold, 1=close_tp, 2=close_sl

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.ep_idx     = np.random.randint(0, len(self.episodes))
        self.current_ep = self.episodes[self.ep_idx]
        self.step_idx   = 0
        return self._obs(), {}

    def step(self, action: int):
        ep   = self.current_ep
        bars = ep["bars"]
        bar  = bars[self.step_idx]

        # ── Reward function ───────────────────────────────────────
        pnl_r = float(bar.get("pnl_r", 0))
        dd    = float(bar.get("drawdown", 0))
        vol   = float(bar.get("volatility", 0))

        base_reward = 0.0
        terminated  = False

        if action == 0:   # Hold
            base_reward = 0.0   # no reward until close

        elif action == 1:   # Take profit
            base_reward = pnl_r   # realise current gain/loss
            terminated  = True

        elif action == 2:   # Cut loss
            base_reward = pnl_r - 0.1   # small penalty for cutting (encourages patience)
            terminated  = True

        # Apply penalties
        dd_penalty  = self.rc.dd_penalty  * max(dd, 0)
        vol_penalty = self.rc.vol_penalty * vol
        reward = base_reward - dd_penalty - vol_penalty

        # Auto-terminate at last bar
        self.step_idx += 1
        if self.step_idx >= len(bars):
            terminated  = True
            reward     += float(ep.get("outcome_r", 0))   # final bar reward

        obs      = self._obs()
        truncated = False
        return obs, float(reward), terminated, truncated, {}

    def _obs(self) -> np.ndarray:
        ep   = self.current_ep
        bars = ep["bars"]
        if self.step_idx < len(bars):
            bar = bars[self.step_idx]
        else:
            bar = bars[-1]
        obs = np.array([
            bar.get("pnl_r",        0.0),
            bar.get("drawdown",     0.0),
            self.step_idx / max(len(bars), 1),
            bar.get("rsi_norm",     0.0),
            bar.get("vol_ratio",    1.0),
            bar.get("regime",       1.0),
            bar.get("atr_ratio",    1.0),
            bar.get("ema_trend",    0.0),
            bar.get("sweep_score",  0.0),
            bar.get("ml_p_win",     0.5),
            bar.get("ai_confidence",0.5),
            bar.get("volatility",   0.0),
        ], dtype=np.float32)
        return np.nan_to_num(obs, nan=0.0)


class RLAgent:
    """
    PPO-based trade management agent.

    Train:   rl_agent.train(episodes)
    Predict: action = rl_agent.predict(obs_vec)
             0=hold, 1=take_profit, 2=cut_loss
    """

    def __init__(self, cfg: AgentConfig):
        self.cfg    = cfg
        self.rc     = cfg.rl
        self._model = None
        self._path  = Path(self.rc.model_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)

    def train(self, episodes: List[dict]) -> dict:
        if not HAS_SB3:
            return {"status": "stable_baselines3_not_installed"}
        if len(episodes) < 10:
            return {"status": "insufficient_episodes", "n": len(episodes)}

        env   = TradingEnv(episodes, self.cfg)
        model = PPO(
            "MlpPolicy", env,
            learning_rate = self.rc.learning_rate,
            n_steps       = self.rc.n_steps,
            gamma         = self.rc.gamma,
            verbose       = 0,
        )
        model.learn(total_timesteps=self.rc.total_timesteps)
        model.save(str(self._path))
        self._model = model
        log.info(f"RL model trained and saved → {self._path}")
        return {"status": "trained", "episodes": len(episodes)}

    def predict(self, obs: np.ndarray) -> int:
        """
        Predict action for current trade state.
        Returns 0 (hold), 1 (take profit), 2 (cut loss).
        Falls back to 0 (hold) if model not loaded.
        """
        if not HAS_SB3 or self._model is None:
            return 0
        try:
            action, _ = self._model.predict(obs.astype(np.float32),
                                            deterministic=True)
            return int(action)
        except Exception as e:
            log.warning(f"RL predict: {e}")
            return 0

    def load(self) -> bool:
        if not HAS_SB3: return False
        try:
            self._model = PPO.load(str(self._path))
            log.info(f"RL model loaded from {self._path}")
            return True
        except Exception as e:
            log.warning(f"RL load: {e}"); return False

    @staticmethod
    def build_episodes(trades_df: pd.DataFrame) -> List[dict]:
        """
        Convert journal trade history into RL training episodes.
        Each episode = one trade with bar-by-bar observations.
        """
        if trades_df.empty: return []
        episodes = []
        for _, row in trades_df.iterrows():
            # Minimal episode from trade metadata
            outcome_r = float(row.get("pnl_r", 0))
            n_bars    = max(1, int(row.get("duration_mins", 60) // 60))
            bars = [{
                "pnl_r":        outcome_r * (i / n_bars),
                "drawdown":     max(0, -outcome_r * (i / n_bars)),
                "rsi_norm":     float(row.get("feat_rsi_norm", 0)),
                "vol_ratio":    float(row.get("feat_vol_ratio", 1)),
                "regime":       float(row.get("feat_regime", 1)),
                "atr_ratio":    float(row.get("feat_atr_ratio", 1)),
                "ema_trend":    float(row.get("feat_ema_trend", 0)),
                "sweep_score":  float(row.get("crt_score", 0)),
                "ml_p_win":     float(row.get("ml_p_win", 0.5)),
                "ai_confidence":float(row.get("ai_confidence", 0.5)),
                "volatility":   float(row.get("feat_volatility", 0)),
            } for i in range(1, n_bars+1)]
            episodes.append({"bars": bars, "outcome_r": outcome_r})
        return episodes
