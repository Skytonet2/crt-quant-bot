"""
skills/registry.py
-------------------------------------------------------------------
SQLite-backed skill store for user-defined trading rules.

Each skill has:
  - Conditions: list of field/op/value checks (AND logic)
  - Actions:    score_boost, threshold overrides, filter skips
  - Stats:      auto-tracked WR, EV, trade count per skill
"""
from __future__ import annotations
import json, logging, operator, sqlite3, time
from pathlib import Path
from typing import Dict, List, Optional

from config.settings import AgentConfig
from strategies.crt import Signal

log = logging.getLogger("skills.registry")

DDL = """
CREATE TABLE IF NOT EXISTS skills (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    name            TEXT UNIQUE NOT NULL,
    description     TEXT DEFAULT '',
    conditions_json TEXT DEFAULT '[]',
    actions_json    TEXT DEFAULT '{}',
    enabled         INTEGER DEFAULT 1,
    created_at      REAL,
    stats_json      TEXT DEFAULT '{}'
);
"""

_OPS = {
    "==": operator.eq,
    "!=": operator.ne,
    "<":  operator.lt,
    "<=": operator.le,
    ">":  operator.gt,
    ">=": operator.ge,
    "in": lambda a, b: a in b,
    "not_in": lambda a, b: a not in b,
}


class SkillRegistry:
    def __init__(self, cfg: AgentConfig):
        self.cfg = cfg
        db_path = Path(cfg.skills.db_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.execute(DDL)
        self._conn.commit()

    # ── CRUD ──────────────────────────────────────────────────────

    def add_skill(
        self, name: str, description: str,
        conditions: List[dict], actions: dict,
    ) -> int:
        """Insert or replace a skill. Returns skill id."""
        cur = self._conn.execute(
            "INSERT OR REPLACE INTO skills "
            "(name, description, conditions_json, actions_json, enabled, created_at, stats_json) "
            "VALUES (?, ?, ?, ?, 1, ?, ?)",
            (name, description, json.dumps(conditions), json.dumps(actions),
             time.time(), json.dumps(self._empty_stats())),
        )
        self._conn.commit()
        log.info(f"Skill added: {name}")
        return cur.lastrowid

    def remove_skill(self, name: str) -> bool:
        cur = self._conn.execute("DELETE FROM skills WHERE name = ?", (name,))
        self._conn.commit()
        return cur.rowcount > 0

    def list_skills(self) -> List[dict]:
        rows = self._conn.execute(
            "SELECT id, name, description, conditions_json, actions_json, "
            "enabled, stats_json FROM skills ORDER BY id"
        ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def toggle_skill(self, name: str) -> Optional[bool]:
        """Toggle enabled. Returns new state or None if not found."""
        row = self._conn.execute(
            "SELECT enabled FROM skills WHERE name = ?", (name,)
        ).fetchone()
        if not row:
            return None
        new_state = 0 if row["enabled"] else 1
        self._conn.execute(
            "UPDATE skills SET enabled = ? WHERE name = ?", (new_state, name))
        self._conn.commit()
        return bool(new_state)

    # ── Matching ──────────────────────────────────────────────────

    def match_skills(self, signal: Signal, features: dict) -> List[dict]:
        """Find all enabled skills whose conditions match."""
        if not self.cfg.skills.enabled:
            return []

        skills = self._conn.execute(
            "SELECT name, conditions_json, actions_json FROM skills "
            "WHERE enabled = 1"
        ).fetchall()

        # Build lookup dict: signal attrs + features
        lookup = {
            "score":        signal.score,
            "regime":       signal.regime,
            "direction":    signal.signal_type.value,
            "timeframe":    signal.timeframe,
            "displacement": signal.displacement,
            "confirmation": signal.confirmation,
        }
        lookup.update(features)

        matched = []
        for sk in skills:
            conditions = json.loads(sk["conditions_json"])
            if self._check_conditions(conditions, lookup):
                matched.append({
                    "name":    sk["name"],
                    "actions": json.loads(sk["actions_json"]),
                })
        return matched

    def _check_conditions(self, conditions: List[dict], lookup: dict) -> bool:
        """All conditions must pass (AND logic)."""
        for cond in conditions:
            field = cond.get("field", "")
            op_str = cond.get("op", "==")
            target = cond.get("value")

            actual = lookup.get(field)
            if actual is None:
                return False  # unknown field → no match

            op_fn = _OPS.get(op_str)
            if op_fn is None:
                return False

            try:
                if not op_fn(actual, target):
                    return False
            except (TypeError, ValueError):
                return False
        return True

    # ── Stats ─────────────────────────────────────────────────────

    def update_stats(self, name: str, outcome: int, pnl_r: float):
        """Update stats after a trade closes. outcome: 1=win, 0=loss."""
        row = self._conn.execute(
            "SELECT stats_json FROM skills WHERE name = ?", (name,)
        ).fetchone()
        if not row:
            return

        stats = json.loads(row["stats_json"])
        stats["n_traded"] = stats.get("n_traded", 0) + 1
        if outcome:
            stats["n_wins"] = stats.get("n_wins", 0) + 1
        else:
            stats["n_losses"] = stats.get("n_losses", 0) + 1
        stats["total_pnl_r"] = round(stats.get("total_pnl_r", 0) + pnl_r, 4)

        n = stats["n_traded"]
        stats["win_rate"] = round(stats.get("n_wins", 0) / max(n, 1), 4)
        stats["avg_pnl_r"] = round(stats["total_pnl_r"] / max(n, 1), 4)

        self._conn.execute(
            "UPDATE skills SET stats_json = ? WHERE name = ?",
            (json.dumps(stats), name))
        self._conn.commit()

    def bump_matched(self, name: str):
        """Increment n_matched counter (skill condition hit, trade may or may not open)."""
        row = self._conn.execute(
            "SELECT stats_json FROM skills WHERE name = ?", (name,)
        ).fetchone()
        if not row:
            return
        stats = json.loads(row["stats_json"])
        stats["n_matched"] = stats.get("n_matched", 0) + 1
        self._conn.execute(
            "UPDATE skills SET stats_json = ? WHERE name = ?",
            (json.dumps(stats), name))
        self._conn.commit()

    def get_stats(self, name: str) -> dict:
        row = self._conn.execute(
            "SELECT stats_json FROM skills WHERE name = ?", (name,)
        ).fetchone()
        return json.loads(row["stats_json"]) if row else {}

    # ── Helpers ───────────────────────────────────────────────────

    @staticmethod
    def _empty_stats() -> dict:
        return {
            "n_matched": 0, "n_traded": 0, "n_wins": 0,
            "n_losses": 0, "total_pnl_r": 0.0,
            "win_rate": 0.0, "avg_pnl_r": 0.0,
        }

    @staticmethod
    def _row_to_dict(row) -> dict:
        return {
            "id":          row["id"],
            "name":        row["name"],
            "description": row["description"],
            "conditions":  json.loads(row["conditions_json"]),
            "actions":     json.loads(row["actions_json"]),
            "enabled":     bool(row["enabled"]),
            "stats":       json.loads(row["stats_json"]),
        }
