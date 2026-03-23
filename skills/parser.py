"""
skills/parser.py
-------------------------------------------------------------------
Claude-powered natural language → structured skill JSON parser.

Takes user text like "when RSI below 30 and regime is trending, boost score by 0.1"
and returns structured conditions + actions that the SkillRegistry can store.
"""
from __future__ import annotations
import json, logging, os
from typing import Optional
from config.settings import AgentConfig

log = logging.getLogger("skills.parser")

KNOWN_FIELDS = [
    "rsi", "adx", "hurst", "regime", "score", "direction",
    "vol_ratio", "atr_ratio", "vwap_dev", "timeframe",
    "ema_trend", "displacement", "confirmation", "body_ratio",
]

KNOWN_ACTIONS = [
    "score_boost", "min_score_override", "skip_ml", "skip_ai",
    "direction_filter", "sl_atr_mult", "tp_r_mult", "size_scalar",
]

SYSTEM_PROMPT = f"""You are parsing a trading rule description into structured JSON.

Available condition fields: {KNOWN_FIELDS}
Available action types: {KNOWN_ACTIONS}
Condition operators: ==, !=, <, <=, >, >=, in, not_in

Regime values: TRENDING, RANGING, COMPRESSION, EXPANSION
Direction values: long, short

Return ONLY valid JSON (no markdown, no explanation):
{{
  "name": "<short_snake_case_name>",
  "description": "<one line description>",
  "conditions": [
    {{"field": "<field_name>", "op": "<operator>", "value": <value>}}
  ],
  "actions": {{
    "<action_name>": <value>
  }},
  "risk_notes": "<brief risk assessment or empty string>",
  "confidence": <float 0-1, how confident you are in the parsing>
}}

Rules:
- Use only fields from the known list
- Numeric comparisons need numeric values, string comparisons need string values
- score_boost: float added to signal score (e.g. 0.1)
- min_score_override: float that replaces the minimum score threshold
- skip_ml/skip_ai: boolean to bypass those filters
- direction_filter: "long" or "short" to only allow one direction
- If the user's intent is unclear, set confidence below 0.5
- Flag dangerous rules (skip_ml+skip_ai, very low thresholds) in risk_notes
"""


class SkillParser:
    def __init__(self, cfg: AgentConfig):
        self.cfg = cfg
        self._client = None
        self._init_client()

    def _init_client(self):
        key = os.environ.get("ANTHROPIC_API_KEY", "")
        if not key:
            return
        try:
            import anthropic
            self._client = anthropic.Anthropic(api_key=key)
        except ImportError:
            log.warning("anthropic package not installed")

    def parse(self, user_text: str) -> Optional[dict]:
        """Parse natural language rule into structured skill JSON.

        Returns dict with keys: name, description, conditions, actions,
        risk_notes, confidence. Or None on failure.
        """
        if self._client is None:
            log.warning("Skill parser: no API client available")
            return None

        try:
            msg = self._client.messages.create(
                model=self.cfg.ai.model,
                max_tokens=512,
                system=SYSTEM_PROMPT,
                messages=[{
                    "role": "user",
                    "content": f"Parse this trading rule:\n\n{user_text}",
                }],
            )
            raw = msg.content[0].text.strip()
            parsed = json.loads(raw)
            return self._validate(parsed)
        except json.JSONDecodeError as e:
            log.warning(f"Skill parser JSON error: {e}")
            return None
        except Exception as e:
            log.warning(f"Skill parser error: {e}")
            return None

    def _validate(self, parsed: dict) -> Optional[dict]:
        """Validate parsed output against known fields/actions."""
        if not isinstance(parsed, dict):
            return None

        # Ensure required keys
        for key in ("name", "conditions", "actions"):
            if key not in parsed:
                return None

        # Validate conditions reference known fields
        conditions = parsed.get("conditions", [])
        valid_conditions = []
        for cond in conditions:
            field = cond.get("field", "")
            if field in KNOWN_FIELDS:
                valid_conditions.append(cond)
            else:
                log.warning(f"Skill parser: unknown field '{field}', skipping")
        parsed["conditions"] = valid_conditions

        # Validate actions reference known actions
        actions = parsed.get("actions", {})
        valid_actions = {}
        for k, v in actions.items():
            if k in KNOWN_ACTIONS:
                valid_actions[k] = v
            else:
                log.warning(f"Skill parser: unknown action '{k}', skipping")
        parsed["actions"] = valid_actions

        if not valid_conditions and not valid_actions:
            return None  # nothing useful parsed

        # Defaults
        parsed.setdefault("description", "")
        parsed.setdefault("risk_notes", "")
        parsed.setdefault("confidence", 0.5)

        return parsed

    def format_preview(self, parsed: dict) -> str:
        """Format parsed skill for Telegram preview (HTML)."""
        lines = [f"<b>Skill: {parsed.get('name', '?')}</b>"]

        if parsed.get("description"):
            lines.append(f"{parsed['description']}")

        lines.append("\n<b>Conditions:</b>")
        for c in parsed.get("conditions", []):
            lines.append(f"  {c['field']} {c['op']} {c['value']}")

        lines.append("\n<b>Actions:</b>")
        for k, v in parsed.get("actions", {}).items():
            lines.append(f"  {k}: {v}")

        risk = parsed.get("risk_notes", "")
        if risk:
            lines.append(f"\n<b>Risk:</b> {risk}")

        conf = parsed.get("confidence", 0)
        lines.append(f"\nParser confidence: {conf:.0%}")
        lines.append("\nReply /confirm to save or /cancel_teach to discard.")
        return "\n".join(lines)
