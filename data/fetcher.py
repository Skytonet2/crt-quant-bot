"""
data/fetcher.py
Multi-exchange OHLCV fetcher with retry logic, caching, and anomaly detection.
"""
from __future__ import annotations
import asyncio, logging, time
from pathlib import Path
from typing import Dict, List, Optional

import ccxt
import numpy as np
import pandas as pd

from config.settings import AgentConfig

log = logging.getLogger("data.fetcher")
COLS = ["time", "open", "high", "low", "close", "volume"]


class MarketDataFetcher:
    def __init__(self, cfg: AgentConfig):
        self.cfg = cfg
        self._exchanges: Dict[str, ccxt.Exchange] = {}
        self._primary = cfg.exchange.name
        self._setup_primary()

    def _setup_primary(self):
        try:
            self.add_exchange(
                name        = self.cfg.exchange.name,
                api_key     = self.cfg.exchange.api_key,
                api_secret  = self.cfg.exchange.api_secret,
                testnet     = self.cfg.exchange.testnet,
                wallet      = self.cfg.exchange.account_address,
                private_key = self.cfg.exchange.private_key,
            )
        except Exception as e:
            log.warning(f"Primary exchange failed ({e}) — falling back to binance")
            self._exchanges["binance"] = ccxt.binance({"enableRateLimit": True})
            self._primary = "binance"

    def add_exchange(self, name: str, api_key="", api_secret="", testnet=False, wallet="", private_key=""):
        cls = getattr(ccxt, name.lower(), ccxt.binance)
        params: dict = {"enableRateLimit": True}
        if api_key:
            params["apiKey"] = api_key
            params["secret"] = api_secret
        if wallet:
            params["walletAddress"] = wallet
        if private_key:
            params["privateKey"] = private_key
        ex = cls(params)
        if testnet:
            try: ex.set_sandbox_mode(True)
            except: pass
        self._exchanges[name.lower()] = ex
        return ex

    @property
    def primary(self) -> ccxt.Exchange:
        return self._exchanges[self._primary]

    _PAGE_SIZE = 1500  # safe batch size for most exchanges

    def fetch_ohlcv(
        self, symbol: str, tf: str, limit: int = 500,
        exchange: str = "", since_ms: Optional[int] = None,
    ) -> Optional[pd.DataFrame]:
        if limit > self._PAGE_SIZE:
            return self._fetch_ohlcv_paginated(symbol, tf, limit, exchange)
        ex  = self._exchanges.get(exchange or self._primary, self.primary)
        cfg = self.cfg.exchange
        for attempt in range(1, cfg.max_retries + 1):
            try:
                kw: dict = {"symbol": symbol, "timeframe": tf, "limit": limit}
                if since_ms: kw["since"] = since_ms
                raw = ex.fetch_ohlcv(**kw)
                if raw:
                    df = self._clean(raw)
                    return self._check_anomalies(df, symbol, tf)
            except ccxt.RateLimitExceeded:
                time.sleep(cfg.retry_delay * attempt)
            except ccxt.NetworkError as e:
                log.warning(f"Network ({attempt}/{cfg.max_retries}): {e}")
                time.sleep(cfg.retry_delay)
            except Exception as e:
                log.error(f"fetch_ohlcv {symbol}/{tf}: {e}")
                return None
        return None

    def _fetch_ohlcv_paginated(
        self, symbol: str, tf: str, limit: int, exchange: str = "",
    ) -> Optional[pd.DataFrame]:
        """Fetch >1500 candles by paginating backwards from now."""
        ex  = self._exchanges.get(exchange or self._primary, self.primary)
        cfg = self.cfg.exchange
        tf_ms = self._tf_to_ms(tf)
        all_raw: list = []
        end_ms = int(time.time() * 1000)
        remaining = limit

        log.info(f"Paginated fetch {symbol}/{tf}: {limit} candles")
        while remaining > 0:
            batch = min(remaining, self._PAGE_SIZE)
            since_ms = end_ms - batch * tf_ms
            fetched = False
            for attempt in range(1, cfg.max_retries + 1):
                try:
                    raw = ex.fetch_ohlcv(symbol=symbol, timeframe=tf,
                                         limit=batch, since=since_ms)
                    if raw:
                        all_raw = raw + all_raw
                        end_ms = since_ms
                        remaining -= len(raw)
                        fetched = True
                        if len(raw) < batch:
                            remaining = 0  # no more data available
                    else:
                        remaining = 0
                    break
                except ccxt.RateLimitExceeded:
                    time.sleep(cfg.retry_delay * attempt)
                except ccxt.NetworkError as e:
                    log.warning(f"Paginate network ({attempt}): {e}")
                    time.sleep(cfg.retry_delay)
                except Exception as e:
                    log.error(f"Paginate {symbol}/{tf}: {e}")
                    remaining = 0
                    break
            if not fetched and remaining > 0:
                break
            time.sleep(0.3)  # rate limit courtesy

        if not all_raw:
            return None
        df = self._clean(all_raw)
        # deduplicate by timestamp
        df = df.drop_duplicates(subset=["time"], keep="last").reset_index(drop=True)
        log.info(f"Paginated fetch done: {len(df)} candles for {symbol}/{tf}")
        return self._check_anomalies(df, symbol, tf)

    @staticmethod
    def _tf_to_ms(tf: str) -> int:
        """Convert timeframe string to milliseconds."""
        units = {"m": 60_000, "h": 3_600_000, "d": 86_400_000, "w": 604_800_000}
        num = int(tf[:-1])
        return num * units.get(tf[-1], 3_600_000)

    def fetch_multi_tf(
        self, symbol: str, tfs: Optional[List[str]] = None, limit: int = 500,
    ) -> Dict[str, pd.DataFrame]:
        tfs = tfs or self.cfg.data.timeframes
        return {tf: df for tf in tfs
                if (df := self.fetch_ohlcv(symbol, tf, limit)) is not None}

    async def async_fetch_ohlcv(self, symbol: str, tf: str, limit: int = 500):
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.fetch_ohlcv, symbol, tf, limit)

    async def async_fetch_multi_tf(self, symbol: str, tfs=None):
        tfs   = tfs or self.cfg.data.timeframes
        tasks = [self.async_fetch_ohlcv(symbol, tf) for tf in tfs]
        dfs   = await asyncio.gather(*tasks, return_exceptions=True)
        return {tf: df for tf, df in zip(tfs, dfs)
                if isinstance(df, pd.DataFrame) and not df.empty}

    def latest_price(self, symbol: str) -> float:
        try:
            t = self.primary.fetch_ticker(symbol)
            return float(t.get("last") or t.get("close") or 0)
        except: return 0.0

    # ── Helpers ────────────────────────────────────────────────────────
    @staticmethod
    def _clean(raw: list) -> pd.DataFrame:
        df = pd.DataFrame(raw, columns=COLS)
        df = df.apply(pd.to_numeric, errors="coerce")
        df.dropna(subset=["time","open","high","low","close"], inplace=True)
        df = df[df["close"] > 0].copy()
        df.sort_values("time", inplace=True)
        df.reset_index(drop=True, inplace=True)
        return df

    @staticmethod
    def _check_anomalies(df: pd.DataFrame, symbol: str, tf: str) -> pd.DataFrame:
        """
        Detect and remove obvious price anomalies:
        - Zero prices
        - Price spikes > 5× rolling median (flash crash / bad tick)
        """
        if df is None or df.empty:
            return df
        for col in ["open","high","low","close"]:
            med    = df[col].rolling(20, min_periods=1).median()
            spike  = (df[col] / med.replace(0, np.nan)) > 5
            n_bad  = spike.sum()
            if n_bad > 0:
                log.warning(f"Anomaly: {n_bad} spike rows in {symbol}/{tf} — removed")
                df = df[~spike]
        return df.reset_index(drop=True)
