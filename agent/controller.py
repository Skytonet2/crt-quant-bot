"""
agent/controller.py
─────────────────────────────────────────────────────────────────────────────
Central Agent Controller — orchestrates all subsystems.

Pipeline per scan cycle (every 60s):
  1.  Fetch market data (cached)
  2.  Compute features
  3.  Detect market regime (per symbol, per TF)
  4.  Run CRT strategy → Signal
  5.  ML prediction → P(win)
  6.  Memory recall → historical precedent
  7.  AI reasoning → confidence score
  8.  Risk gate → can_trade?
  9.  Portfolio gate → correlation, vol target
  10. Execute trade
  11. Record in journal + memory
  12. Monitor open positions (fill, SL/TP, TP1/TP2, trailing)
  13. Self-improvement check (retrain if N new trades)

Telegram commands handled in parallel command loop (every 2s):
  /status /close /pause /resume /entry /help /recalibrate
"""
from __future__ import annotations
import asyncio, logging, time, uuid
from typing import Dict, Optional
import pandas as pd

from ai.reasoning import AIReasoningLayer
from config.settings import AgentConfig, load_config, save_config
from data.cache import DataCache
from data.fetcher import MarketDataFetcher
from evaluation.metrics import PerformanceEvaluator
from execution.engine import ExecutionEngine, LivePosition
from features.engine import FeatureEngine
from journal.logger import TradeJournal
from learning.loop import SelfImprovementLoop
from learning.rl_agent import RLAgent
from memory.store import PatternMemory
from ml.predictor import MLPredictor
from monitoring.notifier import Notifier
from portfolio.allocator import PortfolioAllocator
from regime.detector import RegimeDetector
from risk.manager import RiskManager
from skills.registry import SkillRegistry
from skills.parser import SkillParser
from strategies.crt import CRTStrategy, Signal, SignalType
from strategies.obfvg import OBFVGStrategy

log = logging.getLogger("agent.controller")


class AgentController:
    """
    The single entry point for the live trading agent.
    Instantiate, then call await run().
    """

    def __init__(self, cfg: AgentConfig):
        self.cfg = cfg

        # ── Subsystems ────────────────────────────────────────────────
        self.notifier  = Notifier(cfg)
        self.fetcher   = MarketDataFetcher(cfg)
        self.cache     = DataCache(self.fetcher, cfg)
        self.features  = FeatureEngine(cfg)
        self.regime    = RegimeDetector(cfg)
        self.strategy  = CRTStrategy(cfg)
        self.obfvg     = OBFVGStrategy(cfg)
        self.predictor = MLPredictor(cfg)
        self.ai        = AIReasoningLayer(cfg)
        self.risk      = RiskManager(cfg)
        self.portfolio = PortfolioAllocator(cfg)
        self.execution = ExecutionEngine(cfg, fetcher=self.fetcher)
        self.journal   = TradeJournal(cfg)
        self.memory    = PatternMemory(cfg)
        self.evaluator = PerformanceEvaluator(cfg)
        self.rl_agent  = RLAgent(cfg)
        self.learner   = SelfImprovementLoop(
            cfg, self.journal, self.predictor, self.rl_agent)

        # ── Skills ────────────────────────────────────────────────────
        self.skill_registry = SkillRegistry(cfg)
        self.skill_parser   = SkillParser(cfg)

        # ── State ─────────────────────────────────────────────────────
        self.running       = False
        self.last_cmd_id   = 0
        self._crt_alerts:  Dict[str, Signal] = {}   # pending manual CRT entries
        self._returns_map: Dict[str, pd.Series] = {}
        self._pending_ltf: Dict[str, dict] = {}     # "SYM:TF" -> {signal, created, ...}
        self._teach_pending: Optional[dict] = None   # pending skill for /confirm

    # ── Boot ──────────────────────────────────────────────────────────

    async def run(self):
        log.info(f"{'='*60}")
        log.info(f"  {self.cfg.name} v{self.cfg.version} starting")
        log.info(f"  Environment: {self.cfg.environment}")
        log.info(f"{'='*60}")

        # Load persisted models
        self.predictor.load()
        self.rl_agent.load()

        # Initialise risk
        equity = self._equity()
        self.risk.reset(equity)

        # Sync positions with exchange (clear ghosts from previous runs)
        self.execution.sync_with_exchange()

        # Clear any Telegram webhook
        await self._delete_webhook()

        # Announce startup (async — don't block on Telegram)
        self.notifier.send(
            f"🤖 <b>{self.cfg.name} started</b>\n"
            f"Mode: {self.cfg.environment}\n"
            f"Equity: ${equity:,.2f}\n"
            f"Symbols: {', '.join(self.cfg.data.symbols)}\n"
            "Send /help for commands."
        )

        self.running = True

        # Run three concurrent loops
        await asyncio.gather(
            self._scan_loop(),
            self._monitor_loop(),
            self._command_loop(),
        )

    # ── Scan loop (every scan_interval seconds) ───────────────────────

    async def _scan_loop(self):
        while True:
            if self.running:
                try:
                    await self._scan_all_symbols()
                    # Run self-improvement in thread to avoid blocking command loop
                    loop = asyncio.get_event_loop()
                    await loop.run_in_executor(None, self._check_self_improvement)
                except Exception as e:
                    log.error(f"Scan loop: {e}", exc_info=True)
                    self.notifier.alert_error(str(e))
            await asyncio.sleep(self.cfg.scan_interval)

    async def _scan_all_symbols(self):
        equity = self._equity()
        n_open = len(self.execution.all_positions())

        for sym in self.cfg.data.symbols:
            await asyncio.sleep(0)  # yield to command loop

            # ── 1. Fetch data ────────────────────────────────────────
            dfs = {}
            for tf in self.cfg.data.timeframes:
                df_raw = await self._async_fetch(sym, tf)
                if df_raw is not None and not df_raw.empty:
                    df_feat = self.features.compute(df_raw)
                    if df_feat is not None and not df_feat.empty:
                        dfs[tf] = df_feat

            if not dfs:
                log.warning(f"No data for {sym}")
                continue

            # Keep returns for portfolio correlation checks
            primary_df = dfs.get(self.cfg.data.primary_tf)
            if primary_df is not None and "ret_1" in primary_df.columns:
                self._returns_map[sym] = primary_df["ret_1"].dropna()

            # ── 2. Detect regime (per TF) ────────────────────────────
            regime_map = self.regime.detect_multi_tf(dfs)
            htf_bias   = self.regime.higher_tf_bias(
                dfs, self.cfg.data.htf)
            primary_regime = regime_map.get(
                self.cfg.data.primary_tf, None)

            # ── 3. Volatility circuit breaker ────────────────────────
            if primary_df is not None and "atr" in primary_df.columns:
                atr    = float(primary_df["atr"].iloc[-1])
                atr_ma = float(primary_df["atr"].rolling(20).mean().iloc[-1])
                ok, msg = self.risk.check_volatility_circuit(atr, atr_ma)
                if not ok:
                    self.notifier.alert_circuit(f"{sym}: {msg}")
                    continue

            # ── 4. Scan each CRT timeframe ────────────────────────────
            for tf in self.cfg.crt.scan_tfs:
                await asyncio.sleep(0)  # yield to command loop
                df = dfs.get(tf)
                if df is None or len(df) < 10: continue
                tf_regime = regime_map.get(tf, primary_regime)

                signal = self.strategy.generate_signal(
                    df, sym, tf, regime=tf_regime, htf_bias=htf_bias)

                if not signal.is_tradeable:
                    continue

                # ── 4c. Apply user-taught skills ──────────────────────
                matched_skills = self.skill_registry.match_skills(
                    signal, signal.features)
                skill_names = []
                ml_override = False
                ai_override = False
                for sk in matched_skills:
                    skill_names.append(sk["name"])
                    self.skill_registry.bump_matched(sk["name"])
                    act = sk["actions"]
                    if act.get("score_boost"):
                        signal.score = min(1.0, signal.score + act["score_boost"])
                    if act.get("skip_ml"):
                        ml_override = True
                    if act.get("skip_ai"):
                        ai_override = True
                if skill_names:
                    signal.features["_matched_skills"] = skill_names

                # ── 5. ML filter ──────────────────────────────────────
                vec   = self.features.to_vector(df)
                p_win = self.predictor.predict(vec, self.features.feature_names())

                # ── 6. Memory recall ──────────────────────────────────
                mem_stats = self.memory.recall_stats(vec)
                # Memory boost adjusts AI confidence threshold
                ai_threshold_adj = mem_stats.get("boost", 0.0)

                # ── 7. AI reasoning (run in thread to avoid blocking) ──
                context  = self.features.context_summary(df)
                loop = asyncio.get_event_loop()
                ai_result= await loop.run_in_executor(
                    None, self.ai.evaluate, signal, context, p_win)
                ai_conf  = ai_result.get("confidence", 0.5) + ai_threshold_adj

                # ── 8. Risk gate ──────────────────────────────────────
                can_trade, reason = self.risk.can_trade(equity, n_open)
                if not can_trade:
                    log.info(f"Risk gate {sym}/{tf}: {reason}")
                    continue

                # ── 9. Filter thresholds ──────────────────────────────
                ml_ok = self.predictor.should_trade(p_win) or ml_override
                ai_ok = (ai_conf >= self.cfg.ai.min_confidence) or ai_override

                if not ml_ok or not ai_ok:
                    log.info(
                        f"Filtered {sym}/{tf}: ML={p_win:.1%} "
                        f"AI={ai_conf:.1%} "
                        f"({'OK' if ml_ok else 'FAIL'}/{'OK' if ai_ok else 'FAIL'})")
                    continue

                # ── 9b. LTF confirmation ─────────────────────────────
                if self.cfg.crt.ltf_confirmation:
                    ltf_sig = self._check_ltf_confirmation(
                        sym, tf, signal, dfs, regime_map)
                    if ltf_sig is None:
                        pkey = f"{sym}:{tf}"
                        self._pending_ltf[pkey] = {
                            "signal": signal, "created": time.time(),
                            "p_win": p_win, "ai_conf": ai_conf,
                            "mem_stats": mem_stats,
                        }
                        log.info(f"LTF pending {sym}/{tf} - awaiting confirmation")
                        continue
                    else:
                        signal = ltf_sig

                # ── 10. Portfolio gate ────────────────────────────────
                size, risk_pct = self.risk.position_size(
                    signal, equity, p_win, primary_regime)
                if size <= 0: continue

                approved_size, port_msg = self.portfolio.approve(
                    sym, size, signal.direction, equity, self._returns_map)
                if approved_size <= 0:
                    log.info(f"Portfolio gate {sym}: {port_msg}")
                    continue

                # ── 11. Execute ───────────────────────────────────────
                pos = await self.execution.async_execute(
                    signal, approved_size, equity)
                if pos is None:
                    continue

                # ── 12. Journal + memory ──────────────────────────────
                trade_id = str(uuid.uuid4())[:12]
                self.journal.log_entry(
                    trade_id=trade_id, symbol=sym, direction=signal.signal_type.value,
                    entry_price=signal.entry, size=approved_size,
                    sl=signal.sl, tp1=signal.tp1, tp2=signal.tp2, tp3=signal.tp3,
                    strategy=signal.strategy, timeframe=tf,
                    crt_score=signal.score, ml_p_win=p_win,
                    ai_confidence=ai_conf, regime=signal.regime,
                    features=signal.features, reason=signal.reason,
                )
                # Tag position with trade_id for exit logging
                pos.signal.features["_trade_id"] = trade_id

                self.memory.store(
                    pid=trade_id, vec=vec,
                    regime=signal.regime, symbol=sym,
                )

                # ── 13. Portfolio book ────────────────────────────────
                vol = float(self._returns_map.get(sym, pd.Series()).std() * (252**0.5))
                self.portfolio.add_position(sym, approved_size, signal.direction, vol)

                # ── 14. Notify ────────────────────────────────────────
                self.notifier.alert_entry(pos, risk_pct, p_win, ai_conf, mem_stats)
                n_open += 1
                equity -= equity * risk_pct   # rough equity update
                log.info(
                    f"TRADE OPENED {sym}/{tf} "
                    f"{'LONG' if pos.is_long() else 'SHORT'} "
                    f"size={approved_size} entry={signal.entry:.4f} "
                    f"ML={p_win:.1%} AI={ai_conf:.1%}"
                )
                break   # one trade per symbol per cycle
            else:
                # CRT didn't trade this symbol — try OBFVG
                if self.cfg.obfvg.enabled:
                    await self._scan_obfvg(
                        sym, dfs, regime_map, htf_bias,
                        primary_regime, equity, n_open)

    # ── OBFVG scan (runs if CRT didn't fire) ────────────────────────

    async def _scan_obfvg(
        self, sym, dfs, regime_map, htf_bias, primary_regime, equity, n_open,
    ):
        """Run OB/FVG strategy on all configured timeframes for a symbol."""
        for tf in self.cfg.obfvg.scan_tfs:
            await asyncio.sleep(0)
            df = dfs.get(tf)
            if df is None or len(df) < 20:
                continue
            tf_regime = regime_map.get(tf, primary_regime)

            signal = self.obfvg.generate_signal(
                df, sym, tf, regime=tf_regime, htf_bias=htf_bias)

            if not signal.is_tradeable:
                continue

            # ── ML filter ────────────────────────────────────────
            vec   = self.features.to_vector(df)
            p_win = self.predictor.predict(vec, self.features.feature_names())

            # ── AI reasoning (in thread) ─────────────────────────
            context   = self.features.context_summary(df)
            loop = asyncio.get_event_loop()
            ai_result = await loop.run_in_executor(
                None, self.ai.evaluate, signal, context, p_win)
            ai_conf   = ai_result.get("confidence", 0.5)

            # ── Risk gate ────────────────────────────────────────
            can_trade, reason = self.risk.can_trade(equity, n_open)
            if not can_trade:
                log.info(f"Risk gate {sym}/{tf} OBFVG: {reason}")
                continue

            # ── Filter thresholds ────────────────────────────────
            ml_ok = self.predictor.should_trade(p_win)
            ai_ok = ai_conf >= self.cfg.ai.min_confidence

            if not ml_ok or not ai_ok:
                log.info(
                    f"Filtered OBFVG {sym}/{tf}: ML={p_win:.1%} "
                    f"AI={ai_conf:.1%} "
                    f"({'OK' if ml_ok else 'FAIL'}/{'OK' if ai_ok else 'FAIL'})")
                continue

            # ── LTF confirmation ─────────────────────────────────
            if self.cfg.obfvg.ltf_confirmation:
                ltf_tf = self.cfg.obfvg.ltf_map.get(tf)
                ltf_df = dfs.get(ltf_tf) if ltf_tf else None
                if ltf_df is not None and len(ltf_df) >= 5:
                    ltf_sig = self.obfvg.generate_ltf_confirmation(
                        ltf_df, signal, ltf_tf, tf_regime)
                    if ltf_sig is None:
                        log.info(f"LTF pending OBFVG {sym}/{tf} - awaiting confirmation")
                        continue
                    signal = ltf_sig

            # ── Position sizing ──────────────────────────────────
            size, risk_pct = self.risk.position_size(
                signal, equity, p_win, primary_regime)
            if size <= 0:
                continue
            approved_size, _ = self.portfolio.approve(
                sym, size, signal.direction, equity, self._returns_map)
            if approved_size <= 0:
                continue

            # ── Execute ──────────────────────────────────────────
            pos = await self.execution.async_execute(signal, approved_size, equity)
            if pos:
                trade_id = str(uuid.uuid4())[:12]
                self.journal.log_entry(
                    trade_id=trade_id, symbol=sym,
                    direction=signal.signal_type.value,
                    entry_price=signal.entry, size=approved_size,
                    sl=signal.sl, tp1=signal.tp1, tp2=signal.tp2, tp3=signal.tp3,
                    strategy=signal.strategy, timeframe=tf,
                    crt_score=signal.score, ml_p_win=p_win,
                    ai_confidence=ai_conf, regime=signal.regime,
                    features=signal.features, reason=signal.reason,
                )
                pos.signal.features["_trade_id"] = trade_id
                self.memory.store(pid=trade_id, vec=vec,
                                  regime=signal.regime, symbol=sym)
                self.notifier.alert_entry(pos, risk_pct, p_win, ai_conf, {})
                log.info(
                    f"TRADE OPENED OBFVG {sym}/{tf} "
                    f"{'LONG' if pos.is_long() else 'SHORT'} "
                    f"size={approved_size} entry={signal.entry:.4f}")
                break   # one trade per symbol

    # ── Monitor loop (every monitor_interval seconds) ─────────────────

    async def _monitor_loop(self):
        sync_counter = 0
        while True:
            try:
                # Sync with exchange every 20 cycles (~5 min)
                sync_counter += 1
                if sync_counter >= 20:
                    loop = asyncio.get_event_loop()
                    await loop.run_in_executor(
                        None, self.execution.sync_with_exchange)
                    sync_counter = 0
                await self._monitor_positions()
            except Exception as e:
                log.error(f"Monitor loop: {e}", exc_info=True)
            await asyncio.sleep(self.cfg.monitor_interval)

    async def _monitor_positions(self):
        equity  = self._equity()
        rc      = self.cfg.risk

        for sym, pos in list(self.execution.all_positions().items()):
            px = self._price(sym)
            if px <= 0: continue

            # Confirm fill + place SL/TP
            if not pos.sl_tp_placed:
                loop = asyncio.get_event_loop()
                filled = await loop.run_in_executor(
                    None, self.execution.confirm_and_place_sltp, sym)
                if not filled: continue
                # Send "entered" TG now that fill is confirmed
                self.notifier.send(
                    f"✅ <b>Fill confirmed</b> {sym}\n"
                    f"Entry: {pos.entry:.4f}  SL/TP placed."
                )

            # Grace period — don't check close for 5 minutes
            if time.time() - pos.opened_at < 300: continue

            # Time stop: exit if TP1 not hit within N hours
            if not pos.tp1_taken and rc.time_stop_bars > 0:
                hours_held = (time.time() - pos.opened_at) / 3600
                if hours_held >= rc.time_stop_bars:
                    fill = self.execution.close(sym, "time_stop")
                    if fill: self._on_close(sym, pos, fill, "time_stop")
                    continue

            # TP1 partial close
            if not pos.tp1_taken:
                hit = (px >= pos.tp1 if pos.is_long() else px <= pos.tp1)
                if hit:
                    fill = self.execution.partial_close(sym, rc.tp1_pct)
                    if fill:
                        pos.tp1_taken = True
                        pnl_r = pos.pnl_r(fill)
                        self.notifier.send(
                            f"💰 <b>TP1 {sym}</b>  33% closed @ "
                            f"{fill:.4f}  ({pnl_r:+.2f}R)")

            # TP2 partial close (2.5R → 33%)
            if pos.tp1_taken and not pos.tp2_taken:
                hit = (px >= pos.tp2 if pos.is_long() else px <= pos.tp2)
                if hit:
                    fill = self.execution.partial_close(sym, rc.tp2_pct / (1 - rc.tp1_pct))
                    if fill:
                        pos.tp2_taken = True
                        self.notifier.send(
                            f"🎯 <b>TP2 {sym}</b>  33% closed @ {fill:.4f}")

            # Check RL agent decision (hold / close)
            # Only use RL if model trained on 500+ trades; otherwise unreliable
            rl_min_trades = 500
            journal_n = getattr(self, '_journal_count', 0)
            if journal_n >= rl_min_trades:
                rl_obs = self._build_rl_obs(pos, px)
                rl_action = self.rl_agent.predict(rl_obs)
                if rl_action == 1:   # RL says take profit
                    fill = self.execution.close(sym, "rl_take_profit")
                    if fill: self._on_close(sym, pos, fill, "rl_take_profit")
                elif rl_action == 2:  # RL says cut loss
                    fill = self.execution.close(sym, "rl_cut_loss")
                    if fill: self._on_close(sym, pos, fill, "rl_cut_loss")

    def _on_close(self, sym: str, pos: LivePosition, px: float, reason: str):
        trade_id = pos.signal.features.get("_trade_id", "")
        pnl_r    = pos.pnl_r(px)
        pnl_usd  = pos.pnl_usd(px)
        self.journal.log_exit(trade_id, px, pnl_usd, pnl_r, reason)
        self.memory.update(trade_id, int(pnl_usd > 0), pnl_r)
        self.risk.record_close(pnl_usd, self._equity())
        self.portfolio.remove_position(sym)
        self.notifier.alert_exit(pos, px, reason)

        # Update skill stats
        for sk_name in pos.signal.features.get("_matched_skills", []):
            self.skill_registry.update_stats(sk_name, int(pnl_usd > 0), pnl_r)

    # ── LTF confirmation ───────────────────────────────────────────

    def _check_ltf_confirmation(
        self, sym: str, htf_tf: str, signal: Signal,
        dfs: dict, regime_map: dict,
    ):
        """Check LTF for CRT confirmation of HTF signal.
        Returns LTF signal (merged) or None."""
        ltf_tf = self.cfg.crt.ltf_map.get(htf_tf)
        if not ltf_tf:
            return signal  # no LTF mapping → pass through

        ltf_df = dfs.get(ltf_tf)
        if ltf_df is None or len(ltf_df) < 10:
            return None  # no LTF data

        ltf_regime = regime_map.get(ltf_tf)
        # Route to correct strategy for LTF confirmation
        if signal.strategy == "OBFVG":
            return self.obfvg.generate_ltf_confirmation(
                ltf_df, signal, ltf_tf, regime=ltf_regime)
        return self.strategy.generate_ltf_confirmation(
            ltf_df, signal, ltf_tf, regime=ltf_regime)

    def _check_pending_ltf(self, sym: str, dfs: dict, regime_map: dict,
                           equity: float, n_open: int):
        """Re-check pending LTF signals, expire old ones."""
        timeout_s = self.cfg.crt.ltf_timeout_bars * self.cfg.scan_interval * 60
        expired = []
        for pkey, info in list(self._pending_ltf.items()):
            if not pkey.startswith(f"{sym}:"):
                continue
            if time.time() - info["created"] > timeout_s:
                expired.append(pkey)
                continue

            htf_tf = pkey.split(":")[1]
            ltf_sig = self._check_ltf_confirmation(
                sym, htf_tf, info["signal"], dfs, regime_map)
            if ltf_sig is not None:
                # LTF confirmed! Proceed with execution
                log.info(f"LTF confirmed (pending) {pkey}")
                expired.append(pkey)
                # Re-run from portfolio gate
                size, risk_pct = self.risk.position_size(
                    ltf_sig, equity, info.get("p_win", 0.55), None)
                if size <= 0:
                    continue
                approved_size, _ = self.portfolio.approve(
                    sym, size, ltf_sig.direction, equity, self._returns_map)
                if approved_size <= 0:
                    continue
                import asyncio
                pos = asyncio.get_event_loop().run_until_complete(
                    self.execution.async_execute(ltf_sig, approved_size, equity))
                if pos:
                    self.notifier.alert_entry(
                        pos, risk_pct, info.get("p_win", 0.55),
                        info.get("ai_conf", 0.5), info.get("mem_stats", {}))
                    n_open += 1

        for pkey in expired:
            self._pending_ltf.pop(pkey, None)

    # ── Self-improvement trigger ───────────────────────────────────────

    def _check_self_improvement(self):
        result = self.learner.check_and_run()
        if result:
            self._journal_count = result.get("n_trades", 0)
            self.notifier.alert_retrain(result)

    # ── Command loop (every 2s) ───────────────────────────────────────

    async def _command_loop(self):
        while True:
            try:
                await self._handle_commands()
            except Exception as e:
                log.error(f"Command loop: {e}")
            await asyncio.sleep(2)

    async def _handle_commands(self):
        cmds, self.last_cmd_id = await self._poll_commands(self.last_cmd_id)
        for cmd in cmds:
            c    = cmd["cmd"]
            args = cmd.get("args", [])

            if c == "/help":
                self.notifier.send(
                    "<b>Commands</b>\n\n"
                    "<b>CRT manual entry:</b>\n"
                    "/entry SYM PRICE -- execute pending CRT alert\n"
                    "/crt_pending -- list pending CRT alerts\n"
                    "/crt_cancel SYM -- cancel alert\n\n"
                    "<b>Bot control:</b>\n"
                    "/status -- equity, positions, risk\n"
                    "/close SYM -- market close position\n"
                    "/pause | /resume\n"
                    "/recalibrate -- rerun walk-forward\n\n"
                    "<b>Settings:</b>\n"
                    "/setlev NUM -- set leverage (1-50)\n"
                    "/setrisk PCT -- set risk per trade (0.5-5%)\n"
                    "/golive -- switch to LIVE trading\n"
                    "/gopaper -- switch to PAPER trading\n"
                    "/settings -- show current settings\n"
                    "/train -- retrain ML + RL models\n\n"
                    "<b>Skills:</b>\n"
                    "/teach RULE -- teach a new trading rule\n"
                    "/confirm -- confirm pending skill\n"
                    "/cancel_teach -- cancel pending skill\n"
                    "/skills -- list all skills\n"
                    "/skill_toggle NAME -- enable/disable\n"
                    "/skill_delete NAME -- remove skill\n"
                    "/skill_stats -- per-skill performance\n"
                    "/help -- this message"
                )

            elif c == "/status":
                eq    = self._equity()
                rsumm = self.risk.summary(eq)
                msg   = self.notifier.status_report(
                    eq, self.execution.all_positions(), rsumm,
                    price_fn=self._price)
                pending = list(self._crt_alerts.keys()) + list(self._pending_ltf.keys())
                if pending:
                    msg += f"\n\nPending: {pending}"
                self.notifier.send(msg)

            elif c == "/pause":
                self.running = False
                self.notifier.send("⏸ Bot paused.")

            elif c == "/resume":
                self.running = True
                self.notifier.send("▶️ Bot resumed.")

            elif c == "/close" and args:
                sym = args[0].upper()
                pos = self.execution.get(sym)
                if pos:
                    px = self.execution.close(sym, "/close command")
                    if px: self._on_close(sym, pos, px, "/close")
                else:
                    self.notifier.send(f"No open position for {sym}")

            elif c == "/entry" and len(args) >= 2:
                sym = args[0].upper()
                try:
                    user_px = float(args[1].replace(",",""))
                    await self._execute_crt_entry(sym, user_px)
                except ValueError:
                    self.notifier.send(f"Invalid price: {args[1]}")

            elif c == "/crt_pending":
                if not self._crt_alerts:
                    self.notifier.send("No pending CRT alerts.")
                else:
                    lines = ["<b>Pending CRT alerts:</b>"]
                    for s, sig in self._crt_alerts.items():
                        lines.append(
                            f"  {s} [{sig.timeframe}] "
                            f"{'BULL' if sig.direction>0 else 'BEAR'}\n"
                            f"  → <code>/entry {s} YOUR_PRICE</code>")
                    self.notifier.send("\n".join(lines))

            elif c == "/crt_cancel" and args:
                sym = args[0].upper()
                self._crt_alerts.pop(sym, None)
                self.notifier.send(f"Alert for {sym} cancelled.")

            elif c == "/recalibrate":
                self.notifier.send("Running self-improvement cycle...")
                result = self.learner.run()
                self.notifier.alert_retrain(result)

            # ── Settings commands ─────────────────────────────

            elif c == "/setlev" and args:
                try:
                    lev = int(args[0])
                    if 1 <= lev <= 50:
                        self.cfg.exchange.leverage = lev
                        save_config(self.cfg)
                        self.notifier.send(f"Leverage set to <b>{lev}x</b>")
                    else:
                        self.notifier.send("Leverage must be 1-50")
                except ValueError:
                    self.notifier.send("Usage: /setlev 10")

            elif c == "/setrisk" and args:
                try:
                    pct = float(args[0].replace("%", ""))
                    if 0.5 <= pct <= 5.0:
                        self.cfg.risk.max_risk_per_trade = pct / 100.0
                        save_config(self.cfg)
                        self.notifier.send(
                            f"Risk per trade set to <b>{pct}%</b> "
                            f"(${self._equity() * pct/100:,.0f} per trade)")
                    else:
                        self.notifier.send("Risk must be 0.5-5%")
                except ValueError:
                    self.notifier.send("Usage: /setrisk 1.5")

            elif c == "/golive":
                self.cfg.environment = "live"
                self.cfg.exchange.testnet = False
                self.execution.is_paper = False
                self.execution._init_exchange()
                save_config(self.cfg)
                eq = self._equity()
                self.notifier.send(
                    "!! SWITCHED TO <b>LIVE</b> TRADING !!\n"
                    f"Equity: <b>${eq:,.2f}</b>\n"
                    "Real money at risk. /gopaper to switch back.")

            elif c == "/gopaper":
                self.cfg.environment = "paper"
                self.cfg.exchange.testnet = True
                self.execution.is_paper = True
                save_config(self.cfg)
                self.notifier.send("Switched to <b>PAPER</b> trading.")

            elif c == "/settings":
                eq = self._equity()
                self.notifier.send(
                    f"<b>Current Settings</b>\n"
                    f"━━━━━━━━━━━━━━━━━━━━\n"
                    f"Mode     : <b>{self.cfg.environment.upper()}</b>\n"
                    f"Equity   : <b>${eq:,.2f}</b>\n"
                    f"Leverage : <b>{self.cfg.exchange.leverage}x</b>\n"
                    f"Risk/trade: <b>{self.cfg.risk.max_risk_per_trade*100:.1f}%</b>\n"
                    f"Max DD   : {self.cfg.risk.max_drawdown*100:.0f}%\n"
                    f"Max pos  : {self.cfg.risk.max_positions}\n"
                    f"ML min p : {self.cfg.ml.min_p_win*100:.0f}%\n"
                    f"CRT score: {self.cfg.crt.min_score:.2f}\n"
                    f"Symbols  : {', '.join(self.cfg.data.symbols)}\n"
                    f"OBFVG    : <b>{'ON' if self.cfg.obfvg.enabled else 'OFF'}</b>")

            # ── Skill commands ──────────────────────────────────
            elif c == "/teach" and args:
                desc = " ".join(args)
                parsed = self.skill_parser.parse(desc)
                if parsed is None:
                    self.notifier.send(
                        "Could not parse that rule. Try being more specific.\n"
                        "Example: /teach when RSI below 30 and regime is trending, boost score by 0.1")
                else:
                    self._teach_pending = parsed
                    preview = self.skill_parser.format_preview(parsed)
                    self.notifier.send(preview)

            elif c == "/confirm":
                if self._teach_pending:
                    p = self._teach_pending
                    self.skill_registry.add_skill(
                        p["name"], p.get("description", ""),
                        p["conditions"], p["actions"])
                    self.notifier.send(
                        f"Skill <b>{p['name']}</b> saved and active.")
                    self._teach_pending = None
                else:
                    self.notifier.send("No pending skill to confirm.")

            elif c == "/cancel_teach":
                self._teach_pending = None
                self.notifier.send("Skill teaching cancelled.")

            elif c == "/skills":
                skills = self.skill_registry.list_skills()
                if not skills:
                    self.notifier.send("No skills defined. Use /teach to add one.")
                else:
                    lines = ["<b>Skills:</b>"]
                    for sk in skills:
                        status = "ON" if sk["enabled"] else "OFF"
                        lines.append(
                            f"  [{status}] <b>{sk['name']}</b> - "
                            f"{sk.get('description','')[:50]}")
                    self.notifier.send("\n".join(lines))

            elif c == "/skill_toggle" and args:
                name = args[0]
                new_state = self.skill_registry.toggle_skill(name)
                if new_state is None:
                    self.notifier.send(f"Skill '{name}' not found.")
                else:
                    self.notifier.send(
                        f"Skill <b>{name}</b>: {'enabled' if new_state else 'disabled'}")

            elif c == "/skill_delete" and args:
                name = args[0]
                ok = self.skill_registry.remove_skill(name)
                self.notifier.send(
                    f"Skill '{name}' deleted." if ok else f"Skill '{name}' not found.")

            elif c == "/skill_stats":
                skills = self.skill_registry.list_skills()
                if not skills:
                    self.notifier.send("No skills defined.")
                else:
                    lines = ["<b>Skill Performance:</b>"]
                    for sk in skills:
                        s = sk["stats"]
                        lines.append(
                            f"\n<b>{sk['name']}</b> "
                            f"{'ON' if sk['enabled'] else 'OFF'}\n"
                            f"  Matched: {s.get('n_matched',0)} | "
                            f"Traded: {s.get('n_traded',0)}\n"
                            f"  WR: {s.get('win_rate',0):.0%} | "
                            f"Avg PnL: {s.get('avg_pnl_r',0):+.2f}R")
                    self.notifier.send("\n".join(lines))

            elif c == "/train":
                self.notifier.send("Retraining ML + RL from journal data...")
                try:
                    loop = asyncio.get_event_loop()
                    result = await loop.run_in_executor(None, self._run_retrain)
                    self.notifier.send(result)
                except Exception as e:
                    self.notifier.send(f"Train failed: {e}")

    def _run_retrain(self) -> str:
        """Retrain ML + RL models from journal trades."""
        from journal.logger import TradeJournal
        j = TradeJournal(self.cfg)
        df = j.get_all(closed_only=True)
        if df.empty:
            return "No closed trades in journal yet."
        lines = [f"Journal: {len(df)} trades"]
        # ML
        ml_result = self.predictor.train_from_journal(df)
        lines.append(f"ML: {ml_result.get('status','?')} "
                      f"AUC={ml_result.get('cv_auc', 0):.3f}")
        # RL
        try:
            episodes = self.rl_agent.build_episodes(df)
            if len(episodes) >= 5:
                self.rl_agent.train(episodes)
                lines.append(f"RL: trained ({len(episodes)} episodes)")
            else:
                lines.append(f"RL: skipped ({len(episodes)} episodes, need 5)")
        except Exception as e:
            lines.append(f"RL: error ({e})")
        return "\n".join(lines)

    async def _execute_crt_entry(self, sym: str, user_px: float):
        alert = self._crt_alerts.get(sym)
        if not alert:
            self.notifier.send(f"No pending CRT alert for {sym}")
            return
        if self.execution.is_open(sym):
            self.notifier.send(f"Already in a {sym} position")
            return

        equity = self._equity()
        p_win  = 0.55   # default if ML not available
        size, risk_pct = self.risk.position_size(alert, equity, p_win)

        # Rebuild signal with user entry price
        alert.entry = user_px
        pos = await self.execution.async_execute(alert, size, equity)
        if pos:
            self._crt_alerts.pop(sym, None)
            self.notifier.send(
                f"✅ <b>CRT Trade Queued {sym}</b>\n"
                f"Entry : {user_px:.4f}\n"
                f"SL    : {alert.sl:.4f}\n"
                f"TP1-3 : {alert.tp1:.4f} / {alert.tp2:.4f} / {alert.tp3:.4f}\n"
                f"Awaiting fill for SL/TP placement."
            )

    # ── RL observation builder ────────────────────────────────────────

    def _build_rl_obs(self, pos: LivePosition, px: float):
        import numpy as np
        return np.array([
            pos.pnl_r(px),
            max(0, -pos.pnl_r(px)),   # drawdown proxy
            (time.time() - pos.opened_at) / 3600,
            0.0, 1.0, 1.0, 1.0, 0.0,  # placeholders: rsi, vol, regime, atr, ema
            pos.signal.score,
            0.55, 0.55,    # ml_p_win, ai_confidence (fallback)
            0.0,           # volatility
        ], dtype="float32")

    # ── Utilities ─────────────────────────────────────────────────────

    def _equity(self) -> float:
        try:
            wallet = self.cfg.exchange.account_address
            params = {"user": wallet} if wallet else {}
            bal = self.fetcher.primary.fetch_balance(params)
            total = bal.get("total", {})
            # Try USDC first (HyperLiquid), then USDT, then any non-zero
            equity = total.get("USDC", 0) or total.get("USDT", 0)
            if equity and float(equity) > 0:
                return float(equity)
            for v in total.values():
                if isinstance(v, (int, float)) and v > 0:
                    return float(v)
            log.warning(f"No balance found in: {total}")
            return 10_000.0
        except Exception as e:
            log.warning(f"Balance fetch failed: {e}")
            return 10_000.0

    def _price(self, sym: str) -> float:
        return self.fetcher.latest_price(sym)

    async def _async_fetch(self, sym: str, tf: str):
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None, self.cache.get, sym, tf, self.cfg.data.lookback)

    async def _delete_webhook(self):
        token = self.cfg.monitoring.telegram_token
        if not token: return
        try:
            import aiohttp
            async with aiohttp.ClientSession() as s:
                await s.get(
                    f"https://api.telegram.org/bot{token}/deleteWebhook",
                    params={"drop_pending_updates": "false"}, timeout=8)
        except: pass

    async def _poll_commands(self, last_id: int):
        token = self.cfg.monitoring.telegram_token
        chat  = self.cfg.monitoring.telegram_chat_id
        if not token: return [], last_id
        try:
            import aiohttp
            async with aiohttp.ClientSession() as s:
                async with s.get(
                    f"https://api.telegram.org/bot{token}/getUpdates",
                    params={"offset": last_id+1, "timeout": 2,
                            "allowed_updates": '["message"]'},
                    timeout=aiohttp.ClientTimeout(total=10)) as r:
                    data = await r.json()
            if not data.get("ok"): return [], last_id
            cmds = []
            for upd in data.get("result", []):
                last_id = upd["update_id"]
                text = upd.get("message",{}).get("text","").strip()
                if text.startswith("/"):
                    parts = text.split()
                    cmd   = parts[0].lower().split("@")[0]
                    cmds.append({"cmd": cmd, "args": parts[1:]})
                    log.info(f"CMD: {text}")
            return cmds, last_id
        except Exception as e:
            log.warning(f"poll_commands: {e}")
            return [], last_id


# ── Entry point ───────────────────────────────────────────────────────────

def run_live():
    import asyncio
    cfg = load_config()
    asyncio.run(AgentController(cfg).run())
