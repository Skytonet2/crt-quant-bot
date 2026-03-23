"""
ai/reasoning.py
Claude-powered meta-decision filter. Acts as final sanity check after
CRT + ML approval. Returns confidence score 0.0–1.0.
"""
from __future__ import annotations
import json, logging, os
from config.settings import AgentConfig
from strategies.crt import Signal

log = logging.getLogger("ai.reasoning")

SYSTEM = """You are a senior quant analyst reviewing a proposed CRT trade signal.

You evaluate macro context and regime conditions — NOT the strategy logic.

Return ONLY valid JSON (no markdown):
{
  "confidence": <float 0.0-1.0>,
  "reasoning": "<one sentence>",
  "factors": {
    "trend_alignment": "<strong|moderate|weak|against>",
    "volatility_regime": "<low|moderate|high|extreme>",
    "risk_level": "<low|medium|high>",
    "recommendation": "<proceed|proceed_with_caution|skip>"
  }
}

Confidence: 0.0-0.3=skip, 0.3-0.5=caution, 0.5-0.7=ok, 0.7-1.0=strong."""


class AIReasoningLayer:
    def __init__(self, cfg: AgentConfig):
        self.cfg    = cfg
        self.ac     = cfg.ai
        self._client = None
        if self.ac.enabled:
            self._init()

    def _init(self):
        key = os.environ.get("ANTHROPIC_API_KEY","")
        if not key: return
        try:
            import anthropic
            self._client = anthropic.Anthropic(api_key=key)
        except ImportError:
            log.warning("anthropic package not installed")

    def evaluate(self, signal: Signal, context: dict, p_win: float) -> dict:
        if not self.ac.enabled or self._client is None:
            return self._fallback("disabled")
        try:
            msg = self._client.messages.create(
                model=self.ac.model, max_tokens=self.ac.max_tokens,
                system=SYSTEM,
                messages=[{"role":"user","content":self._prompt(signal,context,p_win)}],
            )
            return self._parse(msg.content[0].text)
        except Exception as e:
            log.warning(f"AI error: {e}")
            conf = 0.6 if self.ac.fail_open else 0.0
            return self._fallback(str(e), conf)

    def should_trade(self, result: dict) -> bool:
        return result.get("confidence", 0.0) >= self.ac.min_confidence

    def _prompt(self, s: Signal, ctx: dict, p_win: float) -> str:
        return f"""Trade Signal:
Symbol: {s.symbol}  Direction: {s.signal_type.value.upper()}
Timeframe: {s.timeframe}  CRT Score: {s.score:.2f}  ML P(win): {p_win:.1%}

Market Context:
  Regime: {ctx.get('regime','?')}  EMA Trend: {ctx.get('ema_trend','?')}
  Far Trend: {ctx.get('far_trend','?')}  RSI: {ctx.get('rsi','?')}
  ADX: {ctx.get('adx','?')}  ATR Ratio: {ctx.get('atr_ratio','?')}
  Hurst: {ctx.get('hurst','?')}  VWAP Dev: {ctx.get('vwap_dev','?')}%
  Vol Spike: {ctx.get('vol_spike',False)}  Volatility: {ctx.get('volatility','?')}

Levels: Entry={s.entry} SL={s.sl} TP1={s.tp1} TP2={s.tp2} TP3={s.tp3}
Risk: {s.risk():.4f}  ATR: {s.atr:.4f}
Reason: {s.reason}"""

    @staticmethod
    def _parse(raw: str) -> dict:
        try:
            data = json.loads(raw.replace("```json","").replace("```","").strip())
            return {
                "confidence": round(float(max(0,min(1,data.get("confidence",0.5)))),3),
                "reasoning":  str(data.get("reasoning","")),
                "factors":    data.get("factors",{}),
            }
        except: return {"confidence":0.5,"reasoning":"parse_error","factors":{}}

    @staticmethod
    def _fallback(reason: str, confidence: float = 0.5) -> dict:
        return {"confidence": confidence, "reasoning": reason, "factors": {}}
