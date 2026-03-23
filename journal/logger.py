"""
journal/logger.py
SQLite trade journal with full metadata per trade.
"""
from __future__ import annotations
import json, logging, sqlite3, time
from pathlib import Path
from typing import List, Optional
import pandas as pd
from config.settings import AgentConfig

log = logging.getLogger("journal.logger")

DDL = """
CREATE TABLE IF NOT EXISTS trades (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    trade_id       TEXT    UNIQUE,
    symbol         TEXT,
    timeframe      TEXT,
    strategy       TEXT,
    direction      TEXT,
    entry_price    REAL,
    exit_price     REAL,
    size           REAL,
    sl             REAL,
    tp1            REAL, tp2 REAL, tp3 REAL,
    pnl_usd        REAL,
    pnl_r          REAL,
    profitable     INTEGER,
    crt_score      REAL,
    ml_p_win       REAL,
    ai_confidence  REAL,
    regime         TEXT,
    features       TEXT,
    entry_reason   TEXT,
    exit_reason    TEXT,
    entry_ts       REAL,
    exit_ts        REAL,
    duration_mins  REAL
);
CREATE INDEX IF NOT EXISTS idx_sym ON trades(symbol);
CREATE INDEX IF NOT EXISTS idx_ts  ON trades(entry_ts);
"""


class TradeJournal:
    def __init__(self, cfg: AgentConfig):
        self.cfg = cfg
        p = Path(cfg.journal.db_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        self._conn: Optional[sqlite3.Connection] = None
        self._init()

    def log_entry(
        self, trade_id: str, symbol: str, direction: str,
        entry_price: float, size: float, sl: float,
        tp1: float, tp2: float, tp3: float,
        strategy: str = "CRT", timeframe: str = "",
        crt_score: float = 0.0, ml_p_win: float = 0.0,
        ai_confidence: float = 0.0, regime: str = "",
        features: dict = None, reason: str = "",
    ):
        try:
            self._db().execute("""
                INSERT OR IGNORE INTO trades
                (trade_id,symbol,timeframe,strategy,direction,
                 entry_price,size,sl,tp1,tp2,tp3,
                 crt_score,ml_p_win,ai_confidence,regime,
                 features,entry_reason,entry_ts)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """, (trade_id,symbol,timeframe,strategy,direction,
                  entry_price,size,sl,tp1,tp2,tp3,
                  crt_score,ml_p_win,ai_confidence,regime,
                  json.dumps(features or {}),reason,time.time()))
            self._db().commit()
        except Exception as e: log.error(f"log_entry: {e}")

    def log_exit(self, trade_id: str, exit_price: float,
                 pnl_usd: float, pnl_r: float, reason: str = ""):
        try:
            row = self._db().execute(
                "SELECT entry_ts FROM trades WHERE trade_id=?",
                (trade_id,)).fetchone()
            dur = (time.time() - row[0]) / 60.0 if row else 0
            self._db().execute("""
                UPDATE trades SET exit_price=?,pnl_usd=?,pnl_r=?,
                profitable=?,exit_reason=?,exit_ts=?,duration_mins=?
                WHERE trade_id=?
            """, (exit_price,pnl_usd,pnl_r,int(pnl_usd>0),
                  reason,time.time(),dur,trade_id))
            self._db().commit()
            log.info(f"Exit {trade_id} pnl=${pnl_usd:+.2f} ({pnl_r:+.2f}R)")
        except Exception as e: log.error(f"log_exit: {e}")

    def get_all(self, closed_only: bool = True) -> pd.DataFrame:
        where = "WHERE exit_ts IS NOT NULL" if closed_only else ""
        try:
            df = pd.read_sql_query(
                f"SELECT * FROM trades {where} ORDER BY entry_ts",
                self._db())
            if "features" in df.columns and not df.empty:
                feat = df["features"].apply(
                    lambda x: pd.Series(json.loads(x) if x else {})).add_prefix("feat_")
                df = pd.concat([df, feat], axis=1)
            return df
        except Exception as e:
            log.error(f"get_all: {e}"); return pd.DataFrame()

    def get_recent(self, n: int = 50) -> pd.DataFrame:
        try:
            return pd.read_sql_query(
                "SELECT * FROM trades WHERE exit_ts IS NOT NULL "
                "ORDER BY exit_ts DESC LIMIT ?", self._db(), params=(n,))
        except: return pd.DataFrame()

    def count_closed(self) -> int:
        try:
            r = self._db().execute(
                "SELECT COUNT(*) FROM trades WHERE exit_ts IS NOT NULL").fetchone()
            return int(r[0]) if r else 0
        except: return 0

    def export_csv(self):
        p = Path(self.cfg.journal.csv_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        df = self.get_all(closed_only=False)
        if not df.empty: df.to_csv(p, index=False)

    def _init(self): self._db().executescript(DDL); self._db().commit()

    def _db(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(
                str(Path(self.cfg.journal.db_path)),
                check_same_thread=False)
            self._conn.execute("PRAGMA journal_mode=WAL")
        return self._conn
