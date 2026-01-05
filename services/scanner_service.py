import asyncio
import copy
import json
import math

import talib as ta
from typing import List, Callable, Optional, Tuple, Dict
import logging
from pathlib import Path
from datetime import datetime, time, timedelta

import numpy as np
import pandas as pd
from data.models import TradePosition
from data.scan_report_repository import ScanReportRepository
from services.candle_models import ZigZagSignalType, Candle
from services.candlestick_bars_service import CandleStickBarService
from services.intraday_screener_service import IntraDayScreenerService
from services.order_execution_service import OrderExecutionService
from data.position_respository import TradePositionRepository
from data.models import TradeSide, TradePosition
from services.daily_stats_service import DailyStatsService, DailyStats
from config.settings import (
    DATABASE_PATH, LAST_TRADING_DAY, TRADE_CONFIG_FILE, TICK_SIZE, TICKERS_FILE
)
from trading.hybrid_adaptive_analyzer import (
    HybridAdaptiveAnalyzer, HybridConfig, HybridAnalysisInput, HybridAnalysisResult
)
from trading.unified_order_flow_analyzer import TradeabilityConfig
from trading.market_cycle_regime import MarketCycleRegime, IntradayRegimeEngine
from dataclasses import dataclass


@dataclass
class TradeConfig:
    confidence: float
    entry_quality: int
    signal_strength: int
    stop_trade: bool
    risk_reward_ratio: float
    max_position_size: int
    min_position_size: int
    risk_amount: int
    max_risk_amount: int
    adx_ignore_candles: int
    ema39_vwap_bands_check: bool
    use_spy_correlation: bool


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
        self.trade_config_file = Path(TRADE_CONFIG_FILE)
        self.daily_stats_service = DailyStatsService(DATABASE_PATH)
        self.trade_config: Optional[TradeConfig] = None
        self.candlestick_service = candlestick_service
        self.order_execution_service = order_execution_service
        self.position_repository = TradePositionRepository()  # Initialize the repository
        self.scan_report_repository = ScanReportRepository()
        self.logger = logging.getLogger(__name__)
        self.screener_service = IntraDayScreenerService(
            ticker_file_path=TICKERS_FILE,
            logger=self.logger
        )
        self._repo_initialized = False

        self.is_running = False
        self.logger.info(f"ScannerService initialized with ticker file: {ticker_file_path}")

    async def initialize(self):
        """Initialize the repository connections"""
        if not self._repo_initialized:
            await self.position_repository.initialize()
            await self.scan_report_repository.initialize()  # Add this line
            await self.screener_service.initialize()
            self._repo_initialized = True
            self.logger.info("ScannerService repositories initialized")
        self.daily_stats_service.preload_date(LAST_TRADING_DAY)

    async def close(self):
        """Close repository connections"""
        if self._repo_initialized:
            await self.position_repository.close()
            await self.scan_report_repository.close()  # Add this line
            await self.screener_service.cleanup()

            self._repo_initialized = False
            self.logger.info("ScannerService repositories closed")

    def load_tickers(self) -> List[str]:
        """Load tickers from text file, one ticker per line"""
        self.logger.debug(f"Loading tickers from {self.ticker_file_path}")
        try:
            with open(self.ticker_file_path, 'r') as file:
                tickers = [line.strip().upper() for line in file if line.strip()]
            with open(self.trade_config_file, 'r') as config_file:
                config_data = json.load(config_file)
                self.trade_config = TradeConfig(**config_data)
            self.logger.info(f"Loaded trade config from {self.trade_config_file}")
            self.logger.info(f"Loaded {len(tickers)} tickers from {self.ticker_file_path}")
            return tickers
        except FileNotFoundError:
            self.logger.error(f"Ticker file not found: {self.ticker_file_path}")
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

    async def scan_ticker(self, ticker: str, spy_candles_15min,
                          etf_ofs_results: Dict[str, HybridAnalysisResult] = None):
        """Scan individual ticker for entry conditions"""
        # self.logger.debug(f"Starting scan for {ticker}")
        try:
            # Check if there's already an active position for this ticker
            existing_position = await self.position_repository.has_active_position(ticker)
            if existing_position:
                self.logger.debug(f"Active position already exists for {ticker}, skipping scan")
                return

            # Get daily context for this ticker
            daily_context = self.daily_stats_service.get_daily_stats(ticker)
            if not daily_context:
                self.logger.debug(f"{ticker}: No daily context available")
                return

            # Get candles from candlestick service
            candles = await self.candlestick_service.get_combined_bars(ticker, daily_context, "15min")
            candles_5min = await self.candlestick_service.get_combined_bars(ticker, daily_context, "5min")
            # self.logger.debug(f"{ticker}: Retrieved {len(candles) if candles else 0} candles")
            # Initialize report bag for this scan
            report_bag = {
                "ticker": ticker,
                "timestamp": datetime.now().isoformat()
            }
            if not candles or len(candles) < 2:
                self.logger.debug(f"{ticker}: Not enough candles to evaluate")
                return
            candle = candles[-1]

            record_scan = True
            enter_into, stop_loss, target_price = await self.check_entry_conditions(ticker, candles, candles_5min,
                                                                                    spy_candles_15min, report_bag)
            # Check entry conditions
            if enter_into:
                self.logger.info(f"Entry conditions met for {ticker}")

                initial_stop_loss = min(stop_loss, candle.low - 1 * TICK_SIZE)
                take_profit = target_price
                if stop_loss <= 0:
                    initial_stop_loss, stop_loss = self.calculate_stop_loss(candle)
                    take_profit = self.calculate_take_profit(candle, candle.close, stop_loss)
                quantity = self.calculate_position_sizing(candle, candle.close, stop_loss,
                                                          account_risk=self.trade_config.risk_amount)

                position_size_rounded = round(quantity / 100) * 100
                final_size = max(self.trade_config.min_position_size, position_size_rounded) if quantity > 0 else 0

                if final_size > self.trade_config.max_position_size:
                    final_size = self.trade_config.max_position_size

                # Execute buy order
                self.logger.info(f"Executing buy order for {ticker}")
                order_result = await self.order_execution_service.buy(
                    symbol=ticker,
                    quantity=final_size,
                    close_price=candle.close,
                    stop_price=initial_stop_loss,
                    take_profit=take_profit
                )

                self.logger.info(f"Buy order executed for {ticker}: {order_result}")

                # Check if order was successful and save position to database
                if order_result.get('success'):
                    order_id = order_result.get('order_id')
                    if order_id:
                        try:
                            # Create position data
                            position = TradePosition(
                                id=None,  # Will be set by database
                                symbol=ticker,
                                entry_price=candle.close,
                                quantity=quantity,
                                direction=TradeSide.LONG,
                                entry_time=datetime.now(),
                                request_id=order_id,
                                stop_loss=stop_loss,
                                target=take_profit,
                                initial_stop_loss=initial_stop_loss,
                                report_bag=report_bag,
                                initial_risk_per_share=abs(candle.close - stop_loss),
                                initial_quantity=quantity,
                                actual_stop_loss=stop_loss
                            )

                            # Save to database using position repository
                            await self.position_repository.add_position(position)
                            self.logger.info(f"Position saved to database for {ticker} with order_id: {order_id}")

                        except Exception as db_error:
                            self.logger.error(f"Failed to save position for {ticker} to database: {db_error}",
                                              exc_info=True)
                    else:
                        self.logger.warning(f"Order successful for {ticker} but no order_id returned")
                else:
                    self.logger.warning(
                        f"Buy order failed for {ticker}: {order_result.get('message', 'Unknown error')}")
            else:
                self.logger.debug(f"No entry conditions met for {ticker}")
            if record_scan:
                # Save scan report to database
                try:
                    await self.scan_report_repository.add_scan_report(ticker, report_bag)
                    # self.logger.debug(f"Scan report saved for {ticker}")
                except Exception as e:
                    self.logger.error(f"Failed to save scan report for {ticker}: {e}", exc_info=True)

        except Exception as e:
            self.logger.error(f"Error scanning {ticker}: {e}", exc_info=True)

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

        # Use candles_1min timestamp if available, otherwise use 15min
        current_time = candles_1min[-5].timestamp + timedelta(minutes=5) if len(candles_1min) >= 5 else candles_15min[
            -1].timestamp

        result = analyzer.analyze(
            HybridAnalysisInput(
                candles_1min=candles_1min,
                candles_5min=candles_5min,
                candles_15min=candles_15min,
                current_time=current_time,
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

        # await self.screener_service.check_and_run_half_past()

        tickers = self.load_tickers()
        if not tickers:
            self.logger.warning("No tickers to scan")
            return
        do_not_trade_tickers = self.load_do_not_trade_tickers()

        tickers = [t for t in tickers if t not in do_not_trade_tickers]

        # Build ETF OFS results (fresh each scan, 1-min candles are cached in candlestick service)
        etf_ofs_results = await self._build_etf_ofs_results()

        self.logger.info(f"Starting scan for {len(tickers)} tickers")



        # Create tasks for concurrent scanning - pass etf_ofs_results
        tasks = [self.scan_ticker(ticker, etf_ofs_results) for ticker in tickers]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Log any exceptions that occurred during scanning
        exceptions = [r for r in results if isinstance(r, Exception)]
        if exceptions:
            self.logger.warning(f"Encountered {len(exceptions)} exceptions during scanning")
            for exc in exceptions:
                self.logger.error(f"Scan exception: {exc}")

        self.logger.info("Completed scan_all_tickers")

    async def _build_etf_ofs_results(self) -> Dict[str, HybridAnalysisResult]:
        """
        Build ETF OFS results fresh each scan.

        - 1-min candles: cached in candlestick service after first hour
        - 5min/15min candles: always fresh
        - OFS: rebuilt each scan with latest data
        """
        # Can't build OFS until IB is complete
        if not self.candlestick_service.is_ib_complete():
            self.logger.info("IB not complete yet, skipping ETF OFS analysis")
            return {}

        etf_ofs_results: Dict[str, HybridAnalysisResult] = {}

        for etf in etf_tickers:
            try:
                daily_context = self.daily_stats_service.get_daily_stats(etf)
                if not daily_context:
                    self.logger.warning(f"No daily context for {etf}, skipping OFS")
                    continue

                # Fresh 5min/15min candles each scan
                candles_15min = await self.candlestick_service.get_combined_bars(etf, daily_context, "15min")
                candles_5min = await self.candlestick_service.get_combined_bars(etf, daily_context, "5min")

                # 1-min candles: fresh during first hour, cached after
                candles_1min = await self.candlestick_service.get_first_hour_bars(etf)

                ib_candle = self.candlestick_service.get_ib_candle(etf)

                if not candles_15min or len(candles_15min) < 2:
                    self.logger.debug(f"Not enough 15min candles for {etf}")
                    continue

                if not ib_candle:
                    self.logger.debug(f"No IB candle for {etf}")
                    continue

                # Get previous daily stats for regime analysis
                prev_daily_stats = self.daily_stats_service.load_last_n_days(etf, LAST_TRADING_DAY, 5)
                if not prev_daily_stats:
                    self.logger.debug(f"No previous daily stats for {etf}")
                    continue

                result = self.get_ofs_result(
                    ticker=etf,
                    candles_15min=candles_15min,
                    candles_1min=candles_1min if candles_1min else [],
                    candles_5min=candles_5min if candles_5min else [],
                    ib_candle=ib_candle,
                    prev_list_of_daily_stats=prev_daily_stats,
                    use_etf_config=True
                )
                etf_ofs_results[etf] = result
                self.logger.debug(
                    f"OFS result for {etf}: direction={result.decision.direction if result.decision else 'N/A'}")

            except Exception as e:
                self.logger.error(f"Error getting OFS result for {etf}: {e}", exc_info=True)

        self.logger.info(f"Built OFS results for {len(etf_ofs_results)} ETFs")
        return etf_ofs_results

    async def start_continuous_scan(self, interval_seconds: int = 60):
        """Start continuous scanning at specified intervals"""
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