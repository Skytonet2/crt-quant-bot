"""
monitoring/notifier.py
Telegram alerts, structured logging, and performance monitoring.
Includes automatic risk reduction when performance deteriorates.
"""
from __future__ import annotations
import asyncio, json, logging, time
from pathlib import Path
from typing import Optional
import requests
from config.settings import AgentConfig
from execution.engine import LivePosition
from strategies.crt import Signal

log = logging.getLogger("monitoring.notifier")


class Notifier:
    def __init__(self, cfg: AgentConfig):
        self.cfg = cfg
        self.mc  = cfg.monitoring
        self._setup_logging()
        self._last_perf_check = 0.0

    # ── Telegram ──────────────────────────────────────────────────────

    def send(self, msg: str, parse_mode: str = "HTML"):
        if not self.mc.telegram_enabled or not self.mc.telegram_token:
            return
        try:
            requests.post(
                f"https://api.telegram.org/bot{self.mc.telegram_token}/sendMessage",
                json={"chat_id": self.mc.telegram_chat_id,
                      "text": msg, "parse_mode": parse_mode},
                timeout=8)
        except Exception as e:
            log.warning(f"Telegram send: {e}")

    def alert_entry(self, pos: LivePosition, size_pct: float,
                    p_win: float, ai_conf: float, mem_stats: dict):
        if not self.mc.alert_on_entry: return
        d = "LONG" if pos.is_long() else "SHORT"
        strategy = getattr(pos.signal, 'strategy', 'CRT')
        risk_r = abs(pos.entry - pos.sl)
        self.send(
            f"<b>{'🟢' if pos.is_long() else '🔴'} {d} {pos.symbol}</b>\n"
            f"Strategy: <b>{strategy}</b>\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"Entry : <code>{pos.entry:.4f}</code>\n"
            f"SL    : <code>{pos.sl:.4f}</code>\n"
            f"TP1   : <code>{pos.tp1:.4f}</code>  (1R)\n"
            f"TP2   : <code>{pos.tp2:.4f}</code>  (2R)\n"
            f"TP3   : <code>{pos.tp3:.4f}</code>  (3R)\n"
            f"Size  : {pos.size:.4f}  ({size_pct:.2%} equity)\n"
            f"ML    : {p_win:.1%}  |  AI: {ai_conf:.1%}\n"
            f"Regime: {pos.signal.regime}\n"
            f"Reason: {pos.signal.reason[:80]}"
        )

    def alert_exit(self, pos: LivePosition, px: float, reason: str):
        if not self.mc.alert_on_exit: return
        pnl_r = pos.pnl_r(px)
        pnl_u = pos.pnl_usd(px)
        emoji = "💰" if pnl_r > 0 else "🔴"
        self.send(
            f"<b>{emoji} CLOSED {pos.symbol}</b>\n"
            f"Exit  : {px:.4f}\n"
            f"PnL   : {pnl_r:+.2f}R  (${pnl_u:+.2f})\n"
            f"Reason: {reason}"
        )

    def alert_signal(self, signal: Signal, p_win: float, ai_conf: float):
        """CRT alert-only (no auto-trade) for manual CRT entries."""
        d    = "⬆️ BULL" if signal.direction > 0 else "⬇️ BEAR"
        self.send(
            f"<b>🎯 CRT SETUP {signal.symbol}</b>  {d}\n"
            f"TF: {signal.timeframe}  Score: {signal.score:.2f}\n"
            f"Entry ref : {signal.entry:.4f}\n"
            f"SL suggest: {signal.sl:.4f}\n"
            f"ML P(win) : {p_win:.1%}  AI: {ai_conf:.1%}\n"
            f"Regime    : {signal.regime}\n"
            f"<i>Reply /entry {signal.symbol} YOUR_PRICE</i>"
        )

    def alert_circuit(self, reason: str):
        if not self.mc.alert_on_circuit: return
        self.send(f"🚨 <b>CIRCUIT BREAKER</b>\n{reason}")

    def alert_retrain(self, metrics: dict):
        self.send(
            f"🔄 <b>Self-Improvement Cycle</b>\n"
            f"Trades: {metrics.get('total_trades',0)}\n"
            f"EV    : {metrics.get('metrics',{}).get('expectancy_r',0):+.3f}R\n"
            f"WR    : {metrics.get('metrics',{}).get('win_rate',0):.1%}\n"
            f"Sharpe: {metrics.get('metrics',{}).get('sharpe',0):.2f}\n"
            f"ML    : {metrics.get('ml_retrain',{}).get('cv_auc',0):.3f} AUC"
        )

    def alert_error(self, error: str):
        if not self.mc.alert_on_error: return
        self.send(f"⚠️ <b>ERROR</b>\n{error[:500]}")

    # ── Performance monitoring ─────────────────────────────────────────

    def check_performance_targets(
        self, metrics: dict, equity: float, peak_equity: float
    ) -> Optional[str]:
        """
        Check if live performance meets targets.
        Returns action string if intervention needed, else None.

        Actions: "reduce_risk" | "pause" | None
        """
        mc = self.mc
        now = time.time()
        if now - self._last_perf_check < mc.perf_check_hours * 3600:
            return None
        self._last_perf_check = now

        sharpe = metrics.get("sharpe", 999)
        mdd    = metrics.get("max_drawdown", 0)

        action = None
        if sharpe < mc.min_sharpe_live:
            msg = (f"Sharpe {sharpe:.2f} < {mc.min_sharpe_live} — "
                   "reducing risk by 50%")
            log.warning(msg)
            self.send(f"⚠️ <b>Performance alert</b>\n{msg}")
            action = "reduce_risk"

        if mdd < mc.min_monthly_return:
            msg = (f"Drawdown {mdd:.1%} < {mc.min_monthly_return:.1%} — "
                   "pausing trading")
            log.warning(msg)
            self.send(f"🚨 <b>Performance halt</b>\n{msg}")
            action = "pause"

        return action

    def status_report(
        self, equity: float, positions: dict, risk_summary: dict,
        price_fn=None,
    ) -> str:
        lines = [
            f"<b>Status Report</b>",
            f"━━━━━━━━━━━━━━━━━━━━",
            f"Equity   : <b>${equity:,.2f}</b>",
            f"Peak DD  : {risk_summary.get('peak_dd',0):.1%}",
            f"Daily PnL: ${risk_summary.get('daily_pnl',0):+.2f}",
            f"Open pos : {len(positions)}",
        ]
        if positions:
            lines.append("")
            lines.append("<b>Positions:</b>")
        for sym, pos in positions.items():
            if hasattr(pos, 'entry'):
                d = "LONG" if pos.is_long() else "SHORT"
                strategy = getattr(pos.signal, 'strategy', '?')
                px = price_fn(sym) if price_fn else 0
                pnl_r = pos.pnl_r(px) if px > 0 else 0
                pnl_u = pos.pnl_usd(px) if px > 0 else 0
                emoji = "+" if pnl_r >= 0 else ""
                lines.append(
                    f"  <b>{sym}</b> {d} [{strategy}]\n"
                    f"    Entry: {pos.entry:.4f}  Now: {px:.4f}\n"
                    f"    PnL: <b>{emoji}{pnl_r:.2f}R</b> (${pnl_u:+.2f})\n"
                    f"    SL: {pos.sl:.4f}  TP1: {pos.tp1:.4f}")
        return "\n".join(lines)

    # ── Logging setup ─────────────────────────────────────────────────

    def _setup_logging(self):
        mc = self.mc
        Path(mc.log_dir).mkdir(parents=True, exist_ok=True)
        level = getattr(logging, mc.log_level.upper(), logging.INFO)
        logging.basicConfig(
            level=level,
            format="%(asctime)s | %(levelname)-8s | %(name)-20s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
            handlers=[
                logging.StreamHandler(),
                logging.FileHandler(
                    f"{mc.log_dir}/crt_agent.log",
                    mode="a", encoding="utf-8"),
            ]
        )
