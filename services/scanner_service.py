import asyncio
from typing import List, Callable, Optional, Tuple, Dict, Any
import logging
from pathlib import Path
from datetime import datetime, timedelta, date
import time
import json

import pytz

from data.position_respository import TradePositionRepository
from data.scan_report_repository import ScanReportRepository
from services.candle_models import ZigZagSignalType, Candle
from services.candlestick_bars_service import CandleStickBarService
from services.intraday_screener_service import IntraDayScreenerService
from services.order_execution_service import OrderExecutionService
from services.daily_stats_service import DailyStatsService, DailyStats
from config.settings import (
    DATABASE_PATH, LAST_TRADING_DAY, TRADE_CONFIG_FILE,  TICKERS_FILE, INPUT_TO_SCREENER_FILE,
)
from trading.candle_enricher import CandleEnricher
from trading.hybrid_adaptive_analyzer import (
    HybridAdaptiveAnalyzer, HybridConfig, HybridAnalysisInput, HybridAnalysisResult
)
from trading.unified_order_flow_analyzer import TradeabilityConfig
from trading.market_cycle_regime import MarketCycleRegime, IntradayRegimeEngine
from trading.trading_session_manager import (
    TradingSessionManager, SymbolAgent, TradeConfig
)
from dataclasses import dataclass



etf_tickers = ["SPY", "XLK", "XLF", "XLE", "XLY", "XLI", "XLP", "XLV", "XLU", "XLB", "XLC", "XLRE"]


class ScannerService:
    def __init__(
            self,
            ticker_file_path: str,
            candlestick_service: CandleStickBarService,
            order_execution_service: OrderExecutionService
    ):
        self.ticker_file_path = Path(ticker_file_path)
        self.ticker_do_not_trade_file_path = Path("data/do_not_trade_tickers.txt")
        self.daily_stats_service = DailyStatsService(DATABASE_PATH)
        self.candlestick_service = candlestick_service
        self.order_execution_service = order_execution_service
        self.trade_config_file = Path(TRADE_CONFIG_FILE)
        self.trade_config: Optional[TradeConfig] = None
        self.logger = logging.getLogger(__name__)
        self.screener_service = IntraDayScreenerService(
            ticker_file_path=TICKERS_FILE,
            logger=self.logger
        )
        self._repo_initialized = False
        self.position_repository = TradePositionRepository()
        self.scan_report_repository = ScanReportRepository()
        # Session manager for per-symbol state
        self.session_manager = TradingSessionManager()
        self._data_preloaded = False
        self._preload_date: Optional[str] = None  # Track which day we preloaded
        self.is_running = False
        self.logger.info(f"ScannerService initialized with ticker file: {ticker_file_path}")

    async def initialize(self):
        """Initialize the repository connections and recover caches if needed."""
        if not self._repo_initialized:
            await self.screener_service.initialize()
            await self.position_repository.initialize()
            await self.scan_report_repository.initialize()
            self._repo_initialized = True
            self.logger.info("ScannerService repositories initialized")

        self.daily_stats_service.preload_date(LAST_TRADING_DAY)


    async def close(self):
        """Close repository connections and save state"""
        if self._repo_initialized:
            await self.screener_service.cleanup()

            self._repo_initialized = False
            self.logger.info("ScannerService repositories closed")

    def load_tickers(self) -> List[str]:
        """Load tickers from text file, one ticker per line"""
        self.logger.debug(f"Loading tickers from {self.ticker_file_path}")
        try:
            with open(self.ticker_file_path, 'r') as file:
                tickers = [line.strip().upper() for line in file if line.strip()]
            self.logger.info(f"Loaded {len(tickers)} tickers from {self.ticker_file_path}")
            return tickers
        except FileNotFoundError:
            self.logger.error(f"Ticker file not found: {self.ticker_file_path}")
            return []
        except Exception as e:
            self.logger.error(f"Error loading tickers: {e}")
            return []

    def load_all_tickers(self) -> List[str]:
        """Load tickers from text file, one ticker per line"""
        screener_file = Path(INPUT_TO_SCREENER_FILE)
        self.logger.debug(f"Loading tickers from {screener_file}")
        try:
            with open(screener_file, 'r') as file:
                tickers = [line.strip().upper() for line in file if line.strip()]
            self.logger.info(f"Loaded {len(tickers)} tickers from {screener_file}")
            return tickers
        except FileNotFoundError:
            self.logger.error(f"Ticker file not found: {screener_file}")
            return []
        except Exception as e:
            self.logger.error(f"Error loading tickers: {e}")
            return []

    def load_do_not_trade_tickers(self) -> List[str]:
        """Load tickers from text file, one ticker per line"""
        self.logger.debug(f"Loading tickers from {self.ticker_file_path}")
        try:
            with open(self.ticker_do_not_trade_file_path, 'r') as file:
                tickers = [line.strip().upper() for line in file if line.strip()]

            return tickers
        except FileNotFoundError:
            self.logger.error(f"Ticker file not found: {self.ticker_do_not_trade_file_path}")
            return []
        except Exception as e:
            self.logger.error(f"Error loading tickers: {e}")
            return []

    async def scan_ticker(self, ticker: str, etf_ofs_results: Dict[str, HybridAnalysisResult] = None) -> Dict[str, Any]:
        """Scan individual ticker for entry conditions"""
        report_bag = {}
        try:
            # Get or create session for this ticker
            symbol_agent = self.session_manager.get_agent(ticker)

            # Check session phase - skip if not tradeable
            if symbol_agent is None:
                symbol_agent = self.session_manager.spin_agent(symbol=ticker, order_execution_service=self.order_execution_service,
                                                candlestick_service=self.candlestick_service, position_repository=self.position_repository,
                                                               )
                daily_context = self.daily_stats_service.get_daily_stats(ticker)
                prev_daily_stats = self.daily_stats_service.load_last_n_days(ticker, LAST_TRADING_DAY, 5)
                symbol_agent = self.session_manager.update_agent(ticker, daily_context, prev_daily_stats )

            report_bag = await symbol_agent.process(self.trade_config, etf_ofs_results)


        except Exception as e:
            self.logger.error(f"Error scanning {ticker}: {e}", exc_info=True)
        return report_bag

    def get_ofs_result(
            self,
            ticker: str,
            candles_15min: List[Candle],
            candles_1min: List[Candle],
            candles_5min: List[Candle],
            ib_candle: Candle,
            prev_list_of_daily_stats: List[DailyStats],
            use_etf_config: bool = False
    ) -> HybridAnalysisResult:
        """
        Get Order Flow Score result for a ticker using hybrid adaptive analysis.

        Args:
            ticker: Symbol to analyze
            candles_15min: 15-minute candles
            candles_1min: 1-minute candles (first hour)
            candles_5min: 5-minute candles
            ib_candle: Initial Balance candle
            prev_list_of_daily_stats: Previous days' daily stats for regime analysis
            use_etf_config: Whether to use ETF-specific tradeability config

        Returns:
            HybridAnalysisResult with OFS decision and scores
        """
        engine = IntradayRegimeEngine()
        previous_day_date = datetime.strptime(prev_list_of_daily_stats[0].date, "%Y-%m-%d").date()
        eod_regime_d1 = engine.run_for_equity_pst_eod(previous_day_date, candles_15min)

        stk_engine = MarketCycleRegime()
        stk_cycle = stk_engine.analyze(
            today_open=ib_candle.open,
            prev_list_of_daily_stats=prev_list_of_daily_stats,
            intraday_regime=eod_regime_d1,
            signals=None
        )

        analyzer = HybridAdaptiveAnalyzer(
            config=HybridConfig()
        )


        result = analyzer.analyze(
            HybridAnalysisInput(
                candles_1min=candles_1min,
                candles_5min=candles_5min,
                candles_15min=candles_15min,
                current_time=datetime.now(pytz.timezone('US/Pacific')),
                symbol=ticker,
                ib_high=ib_candle.high,
                ib_low=ib_candle.low,
            ),
            daily_mmr=stk_cycle.mmr,
            tradeability_config=TradeabilityConfig.for_etfs() if use_etf_config else None,
        )
        return result

    async def scan_all_tickers(self):
        """Scan all tickers concurrently"""
        self.logger.info("Starting scan_all_tickers")
        if not self._repo_initialized:
            await self.initialize()
        with open(self.trade_config_file, 'r') as config_file:
            config_data = json.load(config_file)
            self.trade_config = TradeConfig(**config_data)
        self.logger.info(f"Loaded trade config from {self.trade_config_file}")

        # if self.trade_config.do_intra_scan:
        #     await self.screener_service.check_and_run_quarter_hour()

        tickers = self.load_tickers()
        if not tickers:
            self.logger.warning("No tickers to scan")
            return
        do_not_trade_tickers = self.load_do_not_trade_tickers()

        tickers = [t for t in tickers if t not in do_not_trade_tickers]

        # ========== PRELOAD (skipped if already warm) ==========
        all_symbols = list(set(tickers + etf_tickers))
        if not self._data_preloaded or self._preload_date != date.today().isoformat():
            await self._preload_all_data(all_symbols)
        else:
            self.logger.debug("Data already preloaded today, skipping preload in scan")
        # ========================================================

        # Build ETF OFS results (fresh each scan, 1-min candles are cached in candlestick service)
        etf_ofs_results = await self._build_etf_ofs_results()

        self.logger.info(f"Starting scan for {len(tickers)} tickers")

        # Limit concurrent scans to avoid pool exhaustion
        semaphore = asyncio.Semaphore(20)  # Max 25 concurrent scans

        async def limited_scan(ticker):
            async with semaphore:
                return await self.scan_ticker(ticker, etf_ofs_results)

        # Start timing before line 225
        start_time = time.perf_counter()

        tasks = [limited_scan(ticker) for ticker in tickers]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # End timing after line 226
        elapsed_time = time.perf_counter() - start_time
        self.logger.info(f"Scan execution completed in {elapsed_time:.2f} seconds ({elapsed_time / 60:.2f} minutes)")

        # Save all successful scan reports
        for ticker, result in zip(tickers, results):
            if isinstance(result, Exception):
                self.logger.error(f"Scan exception for {ticker}: {result}")
            elif result:
                await self.scan_report_repository.add_scan_report(ticker, result)

        self.logger.info(f"Saved {sum(1 for r in results if r and not isinstance(r, Exception))} scan reports")

    async def _preload_all_data(self, symbols: List[str]):
        """Preload all DB data - skips if already done today."""
        from datetime import date
        today = date.today().isoformat()

        if self._data_preloaded and self._preload_date == today:
            self.logger.debug("Data already preloaded, skipping")
            return

        if self._preload_date != today:
            self.candlestick_service.clear_db_bars_cache()
            self._data_preloaded = False

        start = time.perf_counter()

        def _bulk_load_all():
            """Runs entirely in background thread."""
            from concurrent.futures import ThreadPoolExecutor

            def _load_single(symbol: str) -> bool:
                try:
                    self.daily_stats_service.get_daily_stats(symbol)
                    self.daily_stats_service.load_last_n_days(symbol, LAST_TRADING_DAY, 5)
                    self.candlestick_service.get_database_bars(symbol, "15min", 100)
                    self.candlestick_service.get_database_bars(symbol, "5min", 100)
                    # Preload historical DataFrames for collector-identical indicator computation
                    self.candlestick_service.get_historical_df(symbol, "15min", 100)
                    self.candlestick_service.get_historical_df(symbol, "5min", 100)
                    self.candlestick_service.get_rvol_baselines(symbol, "15min")
                    self.candlestick_service.get_rvol_baselines(symbol, "5min")
                    return True
                except Exception:
                    return False

            with ThreadPoolExecutor(max_workers=10) as executor:
                return list(executor.map(_load_single, symbols))

        loop = asyncio.get_event_loop()
        results = await loop.run_in_executor(None, _bulk_load_all)

        loaded = sum(results)
        elapsed = time.perf_counter() - start
        self.logger.info(f"Preloaded data for {loaded}/{len(symbols)} symbols in {elapsed:.2f}s")

        self._data_preloaded = True
        self._preload_date = today

    async def _build_etf_ofs_results(self) -> Dict[str, HybridAnalysisResult]:
        if not self.candlestick_service.is_ib_complete():
            self.logger.info("IB not complete yet, skipping ETF OFS analysis")
            return {}

        async def process_single_etf(etf: str) -> Tuple[str, Optional[HybridAnalysisResult]]:
            try:
                daily_context = self.daily_stats_service.get_daily_stats(etf)
                if not daily_context:
                    return (etf, None)

                # Parallel candle fetches
                candles_15min, candles_5min, candles_1min = await asyncio.gather(
                    self.candlestick_service.get_combined_bars(etf, daily_context, "15min"),
                    self.candlestick_service.get_combined_bars(etf, daily_context, "5min"),
                    self.candlestick_service.get_first_hour_bars(etf),
                )
                candle_enricher = CandleEnricher()
                # candle_enricher.enrich_all_sessions(candles_5min, include_eth=False)
                # today_5min_candles = [candle for candle in candles_5min if
                #                       candle.timestamp.date() == candles_5min[-1].timestamp.date()]
                # today_15min_candles = [candle for candle in candles_15min if
                #                        candle.timestamp.date() == candles_5min[-1].timestamp.date()]

                # is_15min_boundary = len(today_5min_candles) % 3 == 0
                # if is_15min_boundary:
                #     candle_enricher.enrich_all_sessions(candles_15min, include_eth=False)

                # ib_candle = None
                # if today_15min_candles and len(today_15min_candles) > 0:
                #     ib_candle = today_15min_candles[0]
                ib_candle =self.candlestick_service.get_ib_candle(etf)

                if not candles_15min or len(candles_15min) < 2 or not ib_candle:
                    return (etf, None)

                prev_daily_stats = self.daily_stats_service.load_last_n_days(etf, LAST_TRADING_DAY, 3)
                if not prev_daily_stats:
                    return (etf, None)

                result = self.get_ofs_result(
                    ticker=etf,
                    candles_15min=candles_15min,
                    candles_1min=candles_1min or [],
                    candles_5min=candles_5min or [],
                    ib_candle=ib_candle,
                    prev_list_of_daily_stats=prev_daily_stats,
                    use_etf_config=True
                )
                return (etf, result)

            except Exception as e:
                self.logger.error(f"Error getting OFS result for {etf}: {e}", exc_info=True)
                return (etf, None)

        # Process all ETFs in parallel
        results = await asyncio.gather(*[process_single_etf(etf) for etf in etf_tickers])

        etf_ofs_results = {etf: result for etf, result in results if result is not None}
        self.logger.info(f"Built OFS results for {len(etf_ofs_results)} ETFs")
        return etf_ofs_results
    async def preload_data(self):
        """
        Public method to preload all DB data (daily stats, candle bars, rvol baselines).
        Call this ~5 minutes before the first scan so caches are warm.
        """
        if not self._repo_initialized:
            await self.initialize()

        tickers = self.load_all_tickers()
        if not tickers:
            self.logger.warning("No tickers to preload")
            return

        do_not_trade_tickers = self.load_do_not_trade_tickers()
        tickers = [t for t in tickers if t not in do_not_trade_tickers]
        all_symbols = list(set(tickers + etf_tickers))
        await self._preload_all_data(all_symbols)

    async def start_continuous_scan(self, interval_seconds: int = 60):
        """Start continuous scanning at specified intervals."""
        self.is_running = True
        self.logger.info(f"Starting continuous scan with {interval_seconds}s interval")

        scan_count = 0
        while self.is_running:
            try:
                scan_count += 1
                self.logger.info(f"Starting scan iteration #{scan_count}")
                await self.scan_all_tickers()
                self.logger.info(f"Completed scan iteration #{scan_count}, sleeping for {interval_seconds}s")
                await asyncio.sleep(interval_seconds)
            except Exception as e:
                self.logger.error(f"Error in continuous scan iteration #{scan_count}: {e}", exc_info=True)
                self.logger.info(f"Continuing after error, sleeping for {interval_seconds}s")
                await asyncio.sleep(interval_seconds)

    def stop_scan(self):
        """Stop continuous scanning"""
        self.is_running = False
        self.logger.info("Stopping scanner service")

    async def __aenter__(self):
        """Async context manager entry"""
        self.logger.debug("Entering ScannerService context manager")
        await self.initialize()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit"""
        if exc_type:
            self.logger.error(f"Exiting ScannerService context manager due to exception: {exc_val}")
        else:
            self.logger.debug("Exiting ScannerService context manager normally")
        self.stop_scan()
        await self.close()