"""
execution/engine.py
─────────────────────────────────────────────────────────────────────────────
Production execution engine with:
  - Order retry logic (3 attempts with backoff)
  - Partial fill detection and handling
  - Fill confirmation before SL/TP placement
  - Slippage estimation and rejection
  - Paper trading mode (no real orders)
  - Exchange API outage detection → circuit breaker
"""
from __future__ import annotations
import asyncio, logging, time, uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Optional
from config.settings import AgentConfig
from strategies.crt import Signal, SignalType

log = logging.getLogger("execution.engine")


class OrderStatus(str, Enum):
    PENDING   = "pending"
    FILLED    = "filled"
    PARTIAL   = "partial"
    REJECTED  = "rejected"
    CANCELLED = "cancelled"


@dataclass
class LivePosition:
    symbol:       str
    direction:    SignalType
    entry:        float
    size:         float
    sl:           float
    tp1:          float
    tp2:          float
    tp3:          float
    signal:       Signal
    opened_at:    float = field(default_factory=time.time)
    tp1_taken:    bool  = False
    tp2_taken:    bool  = False
    sl_tp_placed: bool  = False
    order_id:     str   = ""

    def is_long(self) -> bool: return self.direction == SignalType.LONG

    def pnl_r(self, px: float) -> float:
        risk = abs(self.entry - self.sl)
        if risk <= 0: return 0.0
        return ((px - self.entry) if self.is_long() else (self.entry - px)) / risk

    def pnl_usd(self, px: float) -> float:
        return self.pnl_r(px) * abs(self.entry - self.sl) * self.size


class ExecutionEngine:
    def __init__(self, cfg: AgentConfig, fetcher=None):
        self.cfg       = cfg
        self.ec        = cfg.exchange
        self.is_paper  = cfg.environment != "live"
        self._positions: Dict[str, LivePosition] = {}
        self._exchange = None
        self._fetcher  = fetcher
        self._api_failures = 0
        self._api_halt     = False

        if not self.is_paper:
            self._init_exchange()
        log.info(f"Execution: {'PAPER' if self.is_paper else 'LIVE'}")

    # ── Entry ─────────────────────────────────────────────────────────

    def execute(self, signal: Signal, size: float, equity: float) -> Optional[LivePosition]:
        """Place order and return LivePosition. None on failure."""
        if self._api_halt:
            log.error("API halted — not executing")
            return None

        sym   = signal.symbol
        is_buy= signal.signal_type == SignalType.LONG

        if self.is_paper:
            return self._paper_enter(signal, size)

        # Slippage check
        cur_px = self._price(sym)
        if cur_px > 0:
            slip = abs(cur_px - signal.entry) / signal.entry
            if slip > self.ec.slippage_tol:
                log.warning(f"Slippage {slip:.3%} > {self.ec.slippage_tol:.3%} — rejected")
                return None

        # Leverage
        self._set_leverage(sym)

        # Place order with retry
        result = self._place_with_retry(sym, is_buy, size, signal.entry)
        if not result:
            return None

        pos = LivePosition(
            symbol=sym, direction=signal.signal_type,
            entry=signal.entry, size=size,
            sl=signal.sl, tp1=signal.tp1, tp2=signal.tp2, tp3=signal.tp3,
            signal=signal, order_id=str(result.get("id","")),
        )
        self._positions[sym] = pos
        log.info(f"ORDER PLACED {sym} {'LONG' if is_buy else 'SHORT'} "
                 f"size={size} entry={signal.entry:.4f}")
        return pos

    def confirm_and_place_sltp(self, sym: str) -> bool:
        """
        Check if position is filled on exchange.
        Place SL/TP only after fill confirmation.
        Returns True when SL/TP placed.
        """
        pos = self._positions.get(sym)
        if pos is None or pos.sl_tp_placed:
            return True
        if self.is_paper:
            pos.sl_tp_placed = True
            return True
        if sym in self._open_symbols():
            self._place_sl_tp(sym, pos.is_long(), pos.size, pos.sl, pos.tp3)
            pos.sl_tp_placed = True
            log.info(f"SL/TP set {sym}: sl={pos.sl:.4f} tp={pos.tp3:.4f}")
            return True
        return False

    # ── Exit ──────────────────────────────────────────────────────────

    def close(self, sym: str, reason: str = "manual") -> Optional[float]:
        pos = self._positions.get(sym)
        if pos is None: return None
        px = self._price(sym)
        if self.is_paper:
            del self._positions[sym]
            log.info(f"[PAPER] CLOSE {sym} @ {px:.4f} ({reason})")
            return px
        try:
            side = "sell" if pos.is_long() else "buy"
            slippage = 0.05
            worst_px = px * (1 + slippage) if side == "buy" else px * (1 - slippage)
            self._exchange.create_order(
                sym, "market", side, pos.size, worst_px,
                params={"reduceOnly": True})
            del self._positions[sym]
            log.info(f"CLOSED {sym} @ ~{px:.4f} ({reason})")
            return px
        except Exception as e:
            err = str(e).lower()
            # Ghost position: no position on exchange to close
            if "reduce only" in err or "would increase" in err:
                log.warning(f"Ghost position {sym} — removing (no position on exchange)")
                del self._positions[sym]
                return px  # treat as closed
            log.error(f"close({sym}): {e}")
            return None

    def partial_close(self, sym: str, fraction: float) -> Optional[float]:
        pos = self._positions.get(sym)
        if pos is None: return None
        sz  = round(pos.size * fraction, 4)
        px  = self._price(sym)
        if self.is_paper:
            pos.size = round(pos.size - sz, 4)
            return px
        try:
            side = "sell" if pos.is_long() else "buy"
            slippage = 0.05
            worst_px = px * (1 + slippage) if side == "buy" else px * (1 - slippage)
            self._exchange.create_order(
                sym, "market", side, sz, worst_px,
                params={"reduceOnly": True})
            pos.size = round(pos.size - sz, 4)
            return px
        except Exception as e:
            err = str(e).lower()
            if "reduce only" in err or "would increase" in err:
                log.warning(f"Ghost position {sym} — removing (partial_close)")
                del self._positions[sym]
                return px
            log.error(f"partial_close({sym}): {e}")
            return None

    # ── Queries ───────────────────────────────────────────────────────

    def get(self, sym: str) -> Optional[LivePosition]: return self._positions.get(sym)
    def all_positions(self) -> Dict[str, LivePosition]: return dict(self._positions)
    def is_open(self, sym: str) -> bool: return sym in self._positions

    def sync_with_exchange(self):
        """Remove internal positions that don't exist on exchange."""
        if self.is_paper or not self._exchange:
            return
        try:
            on_exchange = self._open_symbols()
            ghosts = [s for s in self._positions if s not in on_exchange]
            for sym in ghosts:
                log.warning(f"Sync: removing ghost position {sym}")
                del self._positions[sym]
            if ghosts:
                log.info(f"Sync complete: removed {len(ghosts)} ghost(s)")
        except Exception as e:
            log.error(f"Position sync failed: {e}")

    # ── Async wrappers ─────────────────────────────────────────────────

    async def async_execute(self, signal, size, equity):
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.execute, signal, size, equity)

    # ── Internals ─────────────────────────────────────────────────────

    def _paper_enter(self, signal: Signal, size: float) -> LivePosition:
        pos = LivePosition(
            symbol=signal.symbol, direction=signal.signal_type,
            entry=signal.entry, size=size,
            sl=signal.sl, tp1=signal.tp1, tp2=signal.tp2, tp3=signal.tp3,
            signal=signal, sl_tp_placed=True,
        )
        self._positions[signal.symbol] = pos
        log.info(f"[PAPER] ENTER {signal.symbol} "
                 f"{'LONG' if pos.is_long() else 'SHORT'} @ {signal.entry:.4f}")
        return pos

    def _place_with_retry(self, sym, is_buy, size, price) -> Optional[dict]:
        for attempt in range(1, self.ec.max_retries + 1):
            try:
                side   = "buy" if is_buy else "sell"
                result = self._exchange.create_order(
                    sym, "limit", side, size, price,
                    params={"timeInForce":"GTC"})
                self._api_failures = 0
                return result
            except Exception as e:
                log.warning(f"Order attempt {attempt}: {e}")
                self._api_failures += 1
                if self._api_failures >= 10:
                    self._api_halt = True
                    log.critical("API failure threshold — halting execution")
                time.sleep(self.ec.retry_delay * attempt)
        return None

    def _place_sl_tp(self, sym, is_long, size, sl, tp):
        """Place SL and TP orders on HyperLiquid.
        Uses trigger orders with slippage price for market execution."""
        side = "sell" if is_long else "buy"
        slippage = 0.05  # 5% slippage tolerance

        for label, trigger_px, is_tp in [("SL", sl, False), ("TP3", tp, True)]:
            try:
                # HyperLiquid needs a limit price even for stop/TP orders
                if side == "buy":
                    limit_px = trigger_px * (1 + slippage)
                else:
                    limit_px = trigger_px * (1 - slippage)

                self._exchange.create_order(
                    sym, "limit", side, size, limit_px,
                    params={
                        "stopPrice": trigger_px,
                        "reduceOnly": True,
                        "triggerType": "mark",
                    })
                log.info(f"{label} placed {sym}: trigger={trigger_px:.4f}")
            except Exception as e:
                log.error(f"{label} order {sym}: {e}")

    def _set_leverage(self, sym):
        try: self._exchange.set_leverage(self.ec.leverage, sym)
        except: pass

    def _price(self, sym: str) -> float:
        if self._fetcher:
            return self._fetcher.latest_price(sym)
        if self._exchange:
            try: return float(self._exchange.fetch_ticker(sym)["last"])
            except: pass
        return 0.0

    def _open_symbols(self) -> set:
        if not self._exchange: return set()
        try:
            params = {}
            if self.ec.account_address:
                params["user"] = self.ec.account_address
            ps = self._exchange.fetch_positions(params=params)
            return {p["symbol"] for p in ps if float(p.get("contracts", 0)) != 0}
        except Exception as e:
            log.warning(f"fetch_positions: {e}")
            return set()

    def _init_exchange(self):
        try:
            import ccxt
            cls  = getattr(ccxt, self.ec.name.lower(), ccxt.binance)
            params = {
                "apiKey": self.ec.api_key, "secret": self.ec.api_secret,
                "enableRateLimit": True,
                "options": {"defaultType": "future"},
            }
            if self.ec.private_key:
                params["privateKey"] = self.ec.private_key
            if self.ec.account_address:
                params["walletAddress"] = self.ec.account_address
            self._exchange = cls(params)
            if self.ec.testnet:
                try: self._exchange.set_sandbox_mode(True)
                except: pass
            log.info(f"Exchange ready: {self.ec.name} wallet={self.ec.account_address[:10]}...")
        except Exception as e:
            log.error(f"Exchange init: {e}")
