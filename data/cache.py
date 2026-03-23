"""
data/cache.py — Parquet-backed local data cache.
"""
from __future__ import annotations
import json, logging, time
from pathlib import Path
from typing import Dict, Optional
import pandas as pd
from config.settings import AgentConfig
from data.fetcher import MarketDataFetcher

log = logging.getLogger("data.cache")


class DataCache:
    def __init__(self, fetcher: MarketDataFetcher, cfg: AgentConfig):
        self.fetcher  = fetcher
        self.cfg      = cfg
        self.root     = Path(cfg.data.cache_dir)
        self.meta_p   = self.root / "meta.json"
        self.root.mkdir(parents=True, exist_ok=True)
        self._meta: Dict[str, float] = self._load_meta()

    def get(self, symbol: str, tf: str, limit: int = 500,
            force: bool = False) -> Optional[pd.DataFrame]:
        key  = f"{symbol}:{tf}"
        path = self._path(symbol, tf)
        if not force and self._fresh(key) and path.exists():
            try:
                return pd.read_parquet(path)
            except: pass
        df = self.fetcher.fetch_ohlcv(symbol, tf, limit=limit)
        if df is not None and not df.empty:
            try: df.to_parquet(path, index=False)
            except: pass
            self._meta[key] = time.time()
            self._save_meta()
        return df

    def get_multi(self, symbol: str, tfs=None, limit=500, force=False):
        tfs = tfs or self.cfg.data.timeframes
        return {tf: df for tf in tfs
                if (df := self.get(symbol, tf, limit, force)) is not None}

    def _fresh(self, key: str) -> bool:
        return (time.time() - self._meta.get(key, 0)) < self.cfg.data.cache_ttl_min * 60

    def _path(self, sym: str, tf: str) -> Path:
        safe = sym.replace("/","_").replace(":","_")
        p = self.root / safe; p.mkdir(exist_ok=True)
        return p / f"{tf}.parquet"

    def _load_meta(self) -> dict:
        try:
            if self.meta_p.exists():
                return json.loads(self.meta_p.read_text())
        except: pass
        return {}

    def _save_meta(self):
        try: self.meta_p.write_text(json.dumps(self._meta))
        except: pass
