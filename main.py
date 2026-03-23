"""
main.py — CRT Quant Agent CLI
─────────────────────────────────────────────────────────────────────────────
Usage:
  python main.py live           — start live/paper trading agent
  python main.py backtest       — run backtest on configured symbols
  python main.py walkforward    — run walk-forward validation
  python main.py montecarlo     — run Monte Carlo robustness test
  python main.py evolve         — run genetic parameter evolution
  python main.py retrain        — force ML retrain + self-improvement cycle
  python main.py report         — print performance report from journal
"""
import asyncio, logging, sys
from config.settings import load_config

log = logging.getLogger("main")


def cmd_live():
    from agent.controller import AgentController
    cfg = load_config()
    log.info(f"Starting {cfg.name} [{cfg.environment}]")
    asyncio.run(AgentController(cfg).run())


def cmd_backtest():
    from backtesting.engine import BacktestEngine
    from data.cache import DataCache
    from data.fetcher import MarketDataFetcher
    from strategies.crt import CRTStrategy

    cfg     = load_config()
    fetcher = MarketDataFetcher(cfg)
    cache   = DataCache(fetcher, cfg)
    engine  = BacktestEngine(cfg)
    strat   = CRTStrategy(cfg)

    candles = cfg.backtest.candles_history if hasattr(cfg.backtest, 'candles_history') else 2000
    bt_tfs  = cfg.crt.scan_tfs  # e.g. ["1h", "4h", "1d"]

    def _tf_ratio(htf, ltf):
        mins = {"1m":1,"5m":5,"15m":15,"30m":30,"1h":60,"4h":240,"1d":1440}
        return max(1, mins.get(htf, 60) // mins.get(ltf, 15))

    for sym in cfg.data.symbols:
        for tf in bt_tfs:
            print(f"\n{'='*50}\nBacktest: {sym} / {tf} / {candles} candles\n{'='*50}")
            df = cache.get(sym, tf, limit=candles, force=True)
            if df is None or df.empty:
                print(f"  No data for {sym}/{tf}"); continue

            # Fetch LTF data for confirmation if enabled
            ltf_df = None
            ltf_tf = cfg.crt.ltf_map.get(tf)
            if ltf_tf and cfg.crt.ltf_confirmation:
                ltf_limit = candles * _tf_ratio(tf, ltf_tf)
                ltf_df = cache.get(sym, ltf_tf, limit=ltf_limit, force=True)

            result = engine.run(df, strat, sym, tf, ltf_df_raw=ltf_df)
            m = result["metrics"]
            print(f"  Trades    : {m.get('n_trades',0)}")
            print(f"  Win rate  : {m.get('win_rate',0):.1%}")
            print(f"  EV        : {m.get('expectancy_r',0):+.4f}R")
            print(f"  Sharpe    : {m.get('sharpe',0):.2f}")
            print(f"  Max DD    : {m.get('max_drawdown',0):.1%}")
            print(f"  Deploy    : {'YES' if m.get('deployable') else 'NO'}")
            if not m.get('deployable'):
                print(f"  Fails     : {m.get('fail_reasons')}")


def cmd_walkforward():
    from backtesting.walkforward import WalkForwardAnalyzer
    from data.cache import DataCache
    from data.fetcher import MarketDataFetcher
    from strategies.crt import CRTStrategy

    cfg     = load_config()
    fetcher = MarketDataFetcher(cfg)
    cache   = DataCache(fetcher, cfg)
    wf      = WalkForwardAnalyzer(cfg)
    strat   = CRTStrategy(cfg)

    for sym in cfg.data.symbols:
        print(f"\n{'='*50}\nWalk-forward: {sym}\n{'='*50}")
        df = cache.get(sym, cfg.data.primary_tf, limit=2000, force=True)
        if df is None or df.empty: continue
        result = wf.run(df, strat, sym, cfg.data.primary_tf)
        print(f"  Verdict   : {result.get('final_verdict','?')}")
        print(f"  Pass rate : {result.get('n_passed',0)}/{result.get('n_windows',0)}")
        print(f"  Agg EV    : {result.get('agg_ev_r',0):+.4f}R")
        print(f"  Agg Sharpe: {result.get('agg_sharpe',0):.2f}")
        for w in result.get("windows", []):
            status = "PASS" if w["passed"] else "FAIL"
            print(f"    Win {w['window_id']}: {status} "
                  f"test_EV={w['test_ev']:+.3f}R "
                  f"WR={w['test_wr']:.1%} n={w['test_n']}")


def cmd_montecarlo():
    from backtesting.engine import BacktestEngine
    from backtesting.montecarlo import MonteCarloSimulator
    from data.cache import DataCache
    from data.fetcher import MarketDataFetcher
    from strategies.crt import CRTStrategy

    cfg     = load_config()
    fetcher = MarketDataFetcher(cfg)
    cache   = DataCache(fetcher, cfg)
    engine  = BacktestEngine(cfg)
    mc      = MonteCarloSimulator(cfg)
    strat   = CRTStrategy(cfg)

    for sym in cfg.data.symbols:
        print(f"\n{'='*50}\nMonte Carlo: {sym}\n{'='*50}")
        df = cache.get(sym, cfg.data.primary_tf, limit=2000, force=True)
        if df is None: continue
        bt_result = engine.run(df, strat, sym, cfg.data.primary_tf)
        pnl_r = [t.pnl_r for t in bt_result.get("trades", [])]
        if len(pnl_r) < 10:
            print("  Insufficient trades"); continue
        result = mc.run(pnl_r)
        print(f"  P(profit) : {result.get('prob_positive',0):.1%}")
        print(f"  EV median : {result.get('ev_median',0):+.4f}R")
        print(f"  EV 5th pct: {result.get('ev_5pct',0):+.4f}R")
        print(f"  Sharpe 5% : {result.get('sharpe_5pct',0):.2f}")
        print(f"  Robust    : {'YES' if result.get('robust') else 'NO'}")


def cmd_evolve():
    from data.cache import DataCache
    from data.fetcher import MarketDataFetcher
    from evolution.optimizer import StrategyEvolver

    cfg     = load_config()
    fetcher = MarketDataFetcher(cfg)
    cache   = DataCache(fetcher, cfg)
    sym     = cfg.data.symbols[0]

    print(f"\n{'='*50}\nEvolution: {sym}\n{'='*50}")
    df = cache.get(sym, cfg.data.primary_tf, limit=2000, force=True)
    if df is None or len(df) < 200:
        print("Insufficient data"); return

    split   = int(len(df) * cfg.backtest.wf_train_pct)
    train   = df.iloc[:split]
    test    = df.iloc[split:]
    evolver = StrategyEvolver(cfg, train, test, sym, cfg.data.primary_tf)
    best_params, metrics = evolver.evolve()

    print(f"\nBest parameters:")
    for k, v in best_params.items():
        print(f"  {k:<35} {v}")
    print(f"\nTest metrics:")
    print(f"  EV     : {metrics.get('expectancy_r',0):+.4f}R")
    print(f"  Sharpe : {metrics.get('sharpe',0):.2f}")
    print(f"  Trades : {metrics.get('n_trades',0)}")


def cmd_retrain():
    from journal.logger import TradeJournal
    from learning.loop import SelfImprovementLoop
    from learning.rl_agent import RLAgent
    from ml.predictor import MLPredictor

    cfg       = load_config()
    journal   = TradeJournal(cfg)
    predictor = MLPredictor(cfg)
    rl_agent  = RLAgent(cfg)
    learner   = SelfImprovementLoop(cfg, journal, predictor, rl_agent)

    print(f"\n{'='*50}\nForced Self-Improvement Cycle\n{'='*50}")
    result = learner.run()
    m = result.get("metrics", {})
    print(f"  Total trades : {result.get('total_trades',0)}")
    print(f"  EV           : {m.get('expectancy_r',0):+.4f}R")
    print(f"  Win rate     : {m.get('win_rate',0):.1%}")
    print(f"  Sharpe       : {m.get('sharpe',0):.2f}")
    ml = result.get("ml_retrain", {})
    print(f"  ML AUC       : {ml.get('cv_auc',0):.3f}")
    tc = result.get("threshold_changes", {})
    if tc and "crt_score_new" in tc:
        print(f"  CRT threshold: {tc['crt_score_old']:.3f}→{tc['crt_score_new']:.3f}")


def cmd_report():
    from evaluation.metrics import PerformanceEvaluator
    from journal.logger import TradeJournal

    cfg       = load_config()
    journal   = TradeJournal(cfg)
    evaluator = PerformanceEvaluator(cfg)
    df        = journal.get_all(closed_only=True)

    print(f"\n{'='*60}\nPerformance Report  ({len(df)} closed trades)\n{'='*60}")
    if df.empty:
        print("No trades yet."); return

    m = evaluator.compute(df)
    deployable, fails = evaluator.is_deployable(m)

    print(f"  Win rate      : {m.get('win_rate',0):.1%}")
    print(f"  Expectancy    : {m.get('expectancy_r',0):+.4f}R")
    print(f"  Profit Factor : {m.get('profit_factor',0):.2f}")
    print(f"  Max Drawdown  : {m.get('max_drawdown',0):.1%}")
    print(f"  Sharpe        : {m.get('sharpe',0):.2f}")
    print(f"  Sortino       : {m.get('sortino',0):.2f}")
    print(f"  Calmar        : {m.get('calmar',0):.2f}")
    print(f"  Ulcer Index   : {m.get('ulcer_index',0):.2f}")
    print(f"  Stability     : {m.get('stability',0):.2f}")
    print(f"  Total PnL     : ${m.get('total_pnl',0):+,.2f}")
    print(f"  Deployable    : {'YES' if deployable else 'NO'}")
    if not deployable:
        print(f"  Failures      : {fails}")
    if m.get("by_strategy"):
        print(f"\n  By strategy:")
        for s, sm in m["by_strategy"].items():
            print(f"    {s}: n={sm['n']} WR={sm['wr']:.1%} EV={sm['ev']:+.3f}R")

    # Export CSV
    journal.export_csv()
    print(f"\n  Full journal exported → {cfg.journal.csv_path}")


def cmd_bootstrap():
    """Bootstrap ML + RL models from backtest trades.

    Runs backtests across all symbols/TFs, captures signal features,
    writes trades to the journal DB, then trains ML predictor + RL agent.
    """
    import json, time as _time, uuid as _uuid
    from backtesting.engine import BacktestEngine
    from data.cache import DataCache
    from data.fetcher import MarketDataFetcher
    from journal.logger import TradeJournal
    from learning.rl_agent import RLAgent
    from ml.predictor import MLPredictor
    from strategies.crt import CRTStrategy

    cfg     = load_config()
    fetcher = MarketDataFetcher(cfg)
    cache   = DataCache(fetcher, cfg)
    engine  = BacktestEngine(cfg)
    strat   = CRTStrategy(cfg)
    journal = TradeJournal(cfg)

    candles = cfg.backtest.candles_history if hasattr(cfg.backtest, 'candles_history') else 5000
    bt_tfs  = cfg.crt.scan_tfs

    def _tf_ratio(htf, ltf):
        mins = {"1m":1,"5m":5,"15m":15,"30m":30,"1h":60,"4h":240,"1d":1440}
        return max(1, mins.get(htf, 60) // mins.get(ltf, 15))

    all_trades = []
    print(f"\n{'='*60}\nML/RL Bootstrap — collecting backtest trades\n{'='*60}")

    for sym in cfg.data.symbols:
        for tf in bt_tfs:
            print(f"\n  Backtest: {sym} / {tf} ...", end=" ", flush=True)
            df = cache.get(sym, tf, limit=candles, force=True)
            if df is None or df.empty:
                print("no data"); continue

            # LTF data
            ltf_df = None
            ltf_tf = cfg.crt.ltf_map.get(tf)
            if ltf_tf and cfg.crt.ltf_confirmation:
                ltf_limit = candles * _tf_ratio(tf, ltf_tf)
                ltf_df = cache.get(sym, ltf_tf, limit=ltf_limit, force=True)

            result = engine.run(df, strat, sym, tf, ltf_df_raw=ltf_df)
            trades = result.get("trades", [])
            m      = result.get("metrics", {})
            print(f"{len(trades)} trades  EV={m.get('expectancy_r',0):+.3f}R")

            # Write trades to journal with full features
            for t in trades:
                tid = f"bt_{t.id}"
                journal.log_entry(
                    trade_id=tid, symbol=t.symbol, direction=t.direction,
                    entry_price=t.entry, size=t.size,
                    sl=t.sl, tp1=t.tp1, tp2=t.tp2, tp3=t.tp3,
                    strategy=t.strategy, timeframe=t.timeframe or tf,
                    crt_score=t.score, ml_p_win=0.5,
                    ai_confidence=0.5, regime=t.regime,
                    features=t.features, reason=t.reason,
                )
                journal.log_exit(
                    trade_id=tid, exit_price=t.exit_px,
                    pnl_usd=t.pnl_usd, pnl_r=t.pnl_r,
                    reason=t.reason,
                )
                all_trades.append(t)

    n = len(all_trades)
    print(f"\n{'='*60}\nTotal trades collected: {n}\n{'='*60}")

    if n < 30:
        print("Too few trades for ML/RL training. Need at least 30.")
        return

    # ── Train ML ──────────────────────────────────────────────
    print("\nTraining ML predictor...")
    predictor = MLPredictor(cfg)
    journal_df = journal.get_all(closed_only=True)
    ml_result = predictor.train_from_journal(journal_df)
    print(f"  ML status : {ml_result.get('status')}")
    print(f"  Samples   : {ml_result.get('n', 0)}")
    if ml_result.get("cv_auc"):
        print(f"  CV AUC    : {ml_result['cv_auc']:.3f} (+/-{ml_result.get('cv_std',0):.3f})")
    if ml_result.get("top_feats"):
        print(f"  Top feats : {ml_result['top_feats']}")

    # ── Train RL ──────────────────────────────────────────────
    print("\nTraining RL agent...")
    rl_agent = RLAgent(cfg)
    episodes = RLAgent.build_episodes(journal_df)
    if len(episodes) >= 10:
        rl_result = rl_agent.train(episodes)
        print(f"  RL status : {rl_result.get('status')}")
        print(f"  Episodes  : {rl_result.get('n_episodes', 0)}")
    else:
        print(f"  Skipped — only {len(episodes)} episodes (need 10)")

    print(f"\nBootstrap complete! Models saved to:")
    print(f"  ML: {cfg.ml.model_path}")
    print(f"  RL: {cfg.rl.model_path}")
    print(f"  Journal: {cfg.journal.db_path} ({n} trades)")


COMMANDS = {
    "live":        cmd_live,
    "backtest":    cmd_backtest,
    "walkforward": cmd_walkforward,
    "montecarlo":  cmd_montecarlo,
    "evolve":      cmd_evolve,
    "retrain":     cmd_retrain,
    "report":      cmd_report,
    "bootstrap":   cmd_bootstrap,
}

if __name__ == "__main__":
    import os
    os.makedirs("logs", exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)-20s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    cmd = sys.argv[1].lower() if len(sys.argv) > 1 else "live"
    fn  = COMMANDS.get(cmd)
    if fn:
        try:
            fn()
        except KeyboardInterrupt:
            log.info("Shutdown requested")
        except Exception as e:
            log.critical(f"FATAL CRASH: {e}", exc_info=True)
            sys.exit(1)
    else:
        print(f"Unknown command: {cmd}")
        print(f"Available: {', '.join(COMMANDS)}")
        sys.exit(1)
