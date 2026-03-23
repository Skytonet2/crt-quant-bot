"""
features/engine.py
Complete feature engineering pipeline. Converts raw OHLCV into
a rich feature matrix consumed by CRT, ML, AI, and memory modules.
"""
from __future__ import annotations
import logging
from typing import List, Optional
import numpy as np
import pandas as pd
from config.settings import AgentConfig

log = logging.getLogger("features.engine")

# Ordered list used for ML vectors — must stay stable
ML_FEATURES = [
    "ret_1","ret_3","ret_5","ret_10","ret_20",
    "volatility","atr","atr_ratio",
    "ema_trend","ema_slope","ema_far_trend",
    "rsi","rsi_norm",
    "vwap_dev",
    "vol_ratio","vol_spike",
    "body_ratio","upper_wick","lower_wick",
    "sweep_up","sweep_dn",
    "crt_range",
    "adx","di_diff",
    "bb_pos","bb_width",
    "regime",
    "bullish",
    "hurst",
]


class FeatureEngine:
    """
    Stateless feature computation engine.
    All methods return a new/modified DataFrame — no mutation of originals.
    """
    def __init__(self, cfg: AgentConfig):
        self.cfg  = cfg
        self.fcfg = cfg.features

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        if df is None or len(df) < 50:
            return df
        df = df.copy()
        df = self._returns(df)
        df = self._atr(df)
        df = self._volatility(df)
        df = self._ema(df)
        df = self._rsi(df)
        df = self._vwap(df)
        df = self._volume(df)
        df = self._candle_structure(df)
        df = self._sweeps(df)
        df = self._adx(df)
        df = self._bollinger(df)
        df = self._hurst(df)
        df = self._regime(df)
        df.dropna(inplace=True)
        df.reset_index(drop=True, inplace=True)
        return df

    # ── Feature groups ────────────────────────────────────────────────

    def _returns(self, df):
        for lag in self.fcfg.returns_lags:
            df[f"ret_{lag}"] = np.log(df["close"] / df["close"].shift(lag))
        return df

    def _atr(self, df):
        p  = self.fcfg.atr_period
        h, l, c = df["high"], df["low"], df["close"]
        tr = pd.concat([h-l, (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(1)
        df["atr"]       = tr.ewm(span=p, adjust=False).mean()
        atr_ma          = df["atr"].rolling(p*3).mean()
        df["atr_ratio"] = df["atr"] / atr_ma.replace(0, np.nan)
        return df

    def _volatility(self, df):
        df["volatility"] = df.get("ret_1",
                           np.log(df["close"]/df["close"].shift(1))
                           ).rolling(self.fcfg.vol_window).std() * np.sqrt(252*24)
        return df

    def _ema(self, df):
        f, s, t = self.fcfg.ema_fast, self.fcfg.ema_slow, self.fcfg.ema_trend
        df["ema_fast"]     = df["close"].ewm(span=f, adjust=False).mean()
        df["ema_slow"]     = df["close"].ewm(span=s, adjust=False).mean()
        df["ema_far"]      = df["close"].ewm(span=t, adjust=False).mean()
        df["ema_trend"]    = np.where(df["ema_fast"] > df["ema_slow"],  1.0, -1.0)
        df["ema_far_trend"]= np.where(df["close"] > df["ema_far"],      1.0, -1.0)
        df["ema_slope"]    = df["ema_slow"].diff(3) / df["close"].replace(0, np.nan)
        return df

    def _rsi(self, df):
        p     = self.fcfg.rsi_period
        delta = df["close"].diff()
        gain  = delta.clip(lower=0).ewm(span=p, adjust=False).mean()
        loss  = (-delta.clip(upper=0)).ewm(span=p, adjust=False).mean()
        rs    = gain / loss.replace(0, np.nan)
        df["rsi"]      = 100 - 100/(1+rs)
        df["rsi_norm"] = (df["rsi"] - 50) / 50
        return df

    def _vwap(self, df):
        p   = self.fcfg.vwap_period
        typ = (df["high"]+df["low"]+df["close"]) / 3
        df["vwap"]     = (typ*df["volume"]).rolling(p).sum() / \
                          df["volume"].rolling(p).sum()
        df["vwap_dev"] = (df["close"]-df["vwap"]) / df["vwap"].replace(0, np.nan)
        return df

    def _volume(self, df):
        w = self.fcfg.vol_window
        df["vol_ma"]    = df["volume"].rolling(w).mean()
        df["vol_ratio"] = df["volume"] / df["vol_ma"].replace(0, np.nan)
        df["vol_spike"] = (df["vol_ratio"] >= 2.0).astype(float)
        return df

    def _candle_structure(self, df):
        rng  = (df["high"]-df["low"]).replace(0, np.nan)
        body = (df["close"]-df["open"]).abs()
        df["candle_rng"]  = rng
        df["body_ratio"]  = body / rng
        df["upper_wick"]  = (df["high"]-df[["open","close"]].max(1)) / rng
        df["lower_wick"]  = (df[["open","close"]].min(1)-df["low"]) / rng
        df["bullish"]     = (df["close"] > df["open"]).astype(float)
        df["crt_range"]   = (df["body_ratio"] <= self.cfg.crt.body_ratio).astype(float)
        return df

    def _sweeps(self, df):
        n   = 5
        rh  = df["high"].rolling(n).max().shift(1)
        rl  = df["low"].rolling(n).min().shift(1)
        atr = df.get("atr", pd.Series(0.01, index=df.index))
        min_p = atr * self.cfg.crt.min_sweep_atr
        df["sweep_up"] = (
            (df["high"] > rh) & (df["close"] < rh) &
            ((df["high"]-rh) >= min_p)
        ).astype(float)
        df["sweep_dn"] = (
            (df["low"] < rl) & (df["close"] > rl) &
            ((rl-df["low"]) >= min_p)
        ).astype(float)
        return df

    def _adx(self, df):
        p    = self.fcfg.adx_period
        h, l, c = df["high"], df["low"], df["close"]
        tr   = pd.concat([h-l, (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(1)
        dmp  = (h-h.shift()).clip(lower=0)
        dmm  = (l.shift()-l).clip(lower=0)
        dmp  = np.where(dmp > dmm, dmp, 0.0)
        dmm  = np.where(pd.Series(dmm.values, index=df.index) >
                        pd.Series(dmp, index=df.index), dmm, 0.0)
        atr14 = pd.Series(tr).ewm(span=p, adjust=False).mean()
        dip   = 100*pd.Series(dmp, index=df.index).ewm(span=p, adjust=False).mean() / \
                atr14.replace(0, np.nan)
        dim   = 100*pd.Series(dmm, index=df.index).ewm(span=p, adjust=False).mean() / \
                atr14.replace(0, np.nan)
        dx    = 100*(dip-dim).abs() / (dip+dim).replace(0, np.nan)
        df["adx"]     = dx.ewm(span=p, adjust=False).mean()
        df["di_p"]    = dip
        df["di_m"]    = dim
        df["di_diff"] = dip - dim
        return df

    def _bollinger(self, df):
        p, s = self.fcfg.bb_period, self.fcfg.bb_std
        ma   = df["close"].rolling(p).mean()
        std  = df["close"].rolling(p).std()
        df["bb_upper"] = ma + s*std
        df["bb_lower"] = ma - s*std
        width          = df["bb_upper"] - df["bb_lower"]
        df["bb_width"] = width / ma.replace(0, np.nan)
        df["bb_pos"]   = (df["close"]-df["bb_lower"]) / width.replace(0, np.nan)
        return df

    def _hurst(self, df):
        """
        Hurst exponent estimation using R/S analysis.
        H > 0.55 → trending  |  H < 0.45 → mean-reverting  |  ~0.5 → random
        """
        w = self.cfg.regime.hurst_window
        def hurst_rs(series: pd.Series) -> float:
            if len(series) < 20: return 0.5
            try:
                n  = len(series)
                lags = range(2, min(n//2, 20))
                rs   = []
                for lag in lags:
                    sub = series[:lag]
                    m   = sub.mean()
                    dev = (sub - m).cumsum()
                    r   = dev.max() - dev.min()
                    s   = sub.std()
                    if s > 0: rs.append(r/s)
                if len(rs) < 3: return 0.5
                h = np.polyfit(np.log(list(lags)[:len(rs)]), np.log(rs), 1)[0]
                return float(np.clip(h, 0, 1))
            except: return 0.5

        log_ret = np.log(df["close"]/df["close"].shift(1)).dropna()
        hurst_vals = [0.5] * (len(df) - len(log_ret))
        for i in range(len(log_ret)):
            start = max(0, i - w + 1)
            hurst_vals.append(hurst_rs(log_ret.iloc[start:i+1]))
        df["hurst"] = hurst_vals[:len(df)]
        return df

    def _regime(self, df):
        rc = self.cfg.regime
        atr_ratio = df.get("atr_ratio", pd.Series(1.0, index=df.index))
        adx       = df.get("adx",       pd.Series(20.0, index=df.index))
        conds = [
            atr_ratio < rc.atr_compress_mult,
            (atr_ratio >= rc.atr_compress_mult) & (atr_ratio < rc.atr_expand_mult) & (adx < rc.adx_ranging),
            (atr_ratio >= rc.atr_compress_mult) & (atr_ratio < rc.atr_expand_mult) & (adx >= rc.adx_trending),
            atr_ratio >= rc.atr_expand_mult,
        ]
        vals = [0, 1, 2, 3]   # 0=compress 1=range 2=trend 3=expand
        df["regime"] = np.select(conds, vals, default=1).astype(float)
        df["regime_label"] = df["regime"].map(
            {0:"COMPRESSION", 1:"RANGING", 2:"TRENDING", 3:"EXPANSION"})
        return df

    # ── Vector extraction ─────────────────────────────────────────────

    def to_vector(self, df: pd.DataFrame, row: int = -1) -> np.ndarray:
        avail = [c for c in ML_FEATURES if c in df.columns]
        vec   = df.iloc[row][avail].values.astype(np.float64)
        return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)

    def feature_names(self) -> List[str]:
        return list(ML_FEATURES)

    def context_summary(self, df: pd.DataFrame) -> dict:
        if df is None or df.empty: return {}
        r = df.iloc[-1]
        return {
            "close":       float(r.get("close",0)),
            "atr":         round(float(r.get("atr",0)),6),
            "atr_ratio":   round(float(r.get("atr_ratio",1)),3),
            "rsi":         round(float(r.get("rsi",50)),1),
            "regime":      str(r.get("regime_label","UNKNOWN")),
            "ema_trend":   "BULL" if r.get("ema_trend",0)>0 else "BEAR",
            "far_trend":   "BULL" if r.get("ema_far_trend",0)>0 else "BEAR",
            "vwap_dev":    round(float(r.get("vwap_dev",0))*100,3),
            "vol_spike":   bool(r.get("vol_spike",0)),
            "sweep_up":    bool(r.get("sweep_up",0)),
            "sweep_dn":    bool(r.get("sweep_dn",0)),
            "adx":         round(float(r.get("adx",0)),1),
            "hurst":       round(float(r.get("hurst",0.5)),3),
            "bb_pos":      round(float(r.get("bb_pos",0.5)),3),
            "volatility":  round(float(r.get("volatility",0)),6),
        }
