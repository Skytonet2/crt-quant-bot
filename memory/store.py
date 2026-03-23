"""
memory/store.py — Cosine-similarity pattern memory (SQLite-backed).
"""
from __future__ import annotations
import io, logging, sqlite3, time
from pathlib import Path
from typing import List, Optional, Tuple
import numpy as np
from config.settings import AgentConfig

log = logging.getLogger("memory.store")

DDL = """
CREATE TABLE IF NOT EXISTS patterns (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    pattern_id TEXT UNIQUE,
    vector     BLOB,
    outcome    INTEGER DEFAULT -1,
    pnl_r      REAL DEFAULT 0,
    regime     TEXT DEFAULT '',
    symbol     TEXT DEFAULT '',
    strategy   TEXT DEFAULT 'CRT',
    timestamp  REAL
);
CREATE INDEX IF NOT EXISTS idx_outcome ON patterns(outcome);
"""


class PatternMemory:
    def __init__(self, cfg: AgentConfig):
        self.cfg  = cfg
        self.mc   = cfg.memory
        p = Path(self.mc.db_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        self._conn: Optional[sqlite3.Connection] = None
        self._cache: Optional[Tuple] = None
        self._init()

    def store(self, pid: str, vec: np.ndarray, regime="",
              symbol="", strategy="CRT", outcome=-1, pnl_r=0.0):
        try:
            self._db().execute("""
                INSERT OR REPLACE INTO patterns
                (pattern_id,vector,outcome,pnl_r,regime,symbol,strategy,timestamp)
                VALUES (?,?,?,?,?,?,?,?)
            """, (pid, self._blob(vec), outcome, pnl_r, regime, symbol, strategy, time.time()))
            self._db().commit()
            self._cache = None
            self._prune()
        except Exception as e: log.error(f"store: {e}")

    def update(self, pid: str, outcome: int, pnl_r: float):
        try:
            self._db().execute(
                "UPDATE patterns SET outcome=?,pnl_r=? WHERE pattern_id=?",
                (outcome, pnl_r, pid))
            self._db().commit()
            self._cache = None
        except Exception as e: log.error(f"update: {e}")

    def recall(self, query: np.ndarray, top_k: int = None,
               threshold: float = None) -> List[dict]:
        k   = top_k   or self.mc.top_k
        thr = threshold or self.mc.sim_threshold
        mat, meta = self._load()
        if mat is None: return []
        qn = self._norm(query)
        if qn is None: return []
        sims = mat @ qn
        idxs = np.argsort(sims)[::-1]
        out  = []
        for i in idxs:
            if sims[i] < thr or len(out) >= k: break
            m = meta[i]
            out.append({
                "similarity": round(float(sims[i]), 4),
                "outcome":    int(m["outcome"]),
                "pnl_r":      float(m["pnl_r"]),
                "regime":     m["regime"],
                "symbol":     m["symbol"],
                "pid":        m["pid"],
            })
        return out

    def recall_stats(self, query: np.ndarray) -> dict:
        similar = self.recall(query)
        closed  = [p for p in similar if p["outcome"] != -1]
        if not closed:
            return {"n":0,"wr":0.5,"avg_pnl_r":0.0,"boost":0.0}
        wins    = sum(1 for p in closed if p["outcome"]==1)
        wr      = wins / len(closed)
        avg     = float(np.mean([p["pnl_r"] for p in closed]))
        boost   = float(np.clip(0.10*(wr-0.50)/0.15, -0.15, 0.15))
        return {"n":len(similar),"n_closed":len(closed),
                "wr":round(wr,3),"avg_pnl_r":round(avg,3),
                "boost":round(boost,3),"top":similar[:3]}

    # ── Internals ─────────────────────────────────────────────────────

    def _load(self) -> Tuple:
        if self._cache: return self._cache
        rows = self._db().execute(
            "SELECT pattern_id,vector,outcome,pnl_r,regime,symbol FROM patterns"
        ).fetchall()
        if not rows: return None, []
        vecs, meta = [], []
        for r in rows:
            v = self._unblob(r[1])
            n = self._norm(v) if v is not None else None
            if n is not None:
                vecs.append(n)
                meta.append({"pid":r[0],"outcome":r[2],"pnl_r":r[3],"regime":r[4],"symbol":r[5]})
        mat = np.vstack(vecs) if vecs else None
        self._cache = (mat, meta)
        return mat, meta

    def _prune(self):
        n = self._db().execute("SELECT COUNT(*) FROM patterns").fetchone()[0]
        if n > self.mc.max_patterns:
            self._db().execute(
                "DELETE FROM patterns WHERE id IN "
                "(SELECT id FROM patterns ORDER BY timestamp ASC LIMIT ?)",
                (n - self.mc.max_patterns,))
            self._db().commit()

    @staticmethod
    def _norm(v: np.ndarray) -> Optional[np.ndarray]:
        if v is None: return None
        v = np.nan_to_num(v.astype(np.float32))
        n = np.linalg.norm(v)
        return (v/n) if n > 1e-8 else None

    @staticmethod
    def _blob(v: np.ndarray) -> bytes:
        b = io.BytesIO(); np.save(b, v.astype(np.float32)); return b.getvalue()

    @staticmethod
    def _unblob(b: bytes) -> Optional[np.ndarray]:
        try: return np.load(io.BytesIO(b))
        except: return None

    def _init(self): self._db().executescript(DDL)

    def _db(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(
                str(Path(self.mc.db_path)), check_same_thread=False)
            self._conn.execute("PRAGMA journal_mode=WAL")
        return self._conn
