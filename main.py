#!/usr/bin/env python3
"""
Production-Grade Trading Console Application

A comprehensive trading system that runs as a console application with:
- Real-time trade monitoring
- Scheduled market scanning
- Position management
- Comprehensive logging and monitoring
- Graceful shutdown handling
"""

import asyncio
import logging
import signal
import sys
from time import time as time_func, sleep
import threading
from datetime import datetime, timedelta, time
from pathlib import Path
from typing import Dict, Any
import pytz

from services.alpaca_service import AlpacaService
from services.trade_monitor import TradeMonitor
from services.scanner_service import ScannerService
from services.order_execution_service import OrderExecutionService
from services.candlestick_bars_service import CandleStickBarService
from data.models import TradeSide
from data.position_respository import TradePositionRepository
from services.intraday_ema_screener_service import IntraDayEMAScreenerService
from services.intraday_screener_input_generator_service import IntraDayScreenerInputGeneratorService
from config.settings import (
    DATABASE_PATH, API_KEY, API_SECRET, BASE_URL,
    LOG_LEVEL, TRADERPOST_URL, TICKERS_FILE, LAST_TRADING_DAY
)


class TradingConsoleApplication:
    """
    Main trading console application managing all services and lifecycle.

    Features:
    - Trade monitoring with real-time position tracking
    - Market scanning on scheduled intervals
    - Position management and reporting
    - Comprehensive logging and error handling
    - Graceful shutdown with proper cleanup
    """

    def __init__(self):
        """Initialize the trading application."""
        self.setup_logging()
        self.logger = logging.getLogger(__name__)

        # Application state
        self.shutdown_event = threading.Event()
        self.is_running = False
        self.startup_time = datetime.now()

        # Async event loop management
        self.loop = None
        self.loop_thread = None

        # Background task references
        self.monitor_task = None
        self.scanner_task = None
        self.status_task = None
        self.ema_screener_task = None
        self.input_generator_task = None
        self._preload_date: str = ""  # Track which day we preloaded
        # Initialize services
        self._initialize_services()

        # Setup signal handlers for graceful shutdown
        self._setup_signal_handlers()

        self.logger.info("Trading Console Application initialized")

    def setup_logging(self):
        """Configure comprehensive logging with different levels per handler."""
        log_level = getattr(logging, LOG_LEVEL.upper(), logging.INFO)

        # Create logs directory
        log_dir = Path("logs")
        log_dir.mkdir(exist_ok=True)

        # Create handlers with individual levels
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.INFO)  # Less verbose for console

        daily_file_handler = logging.FileHandler(
            log_dir / f"trading_app_{datetime.now().strftime('%Y%m%d')}.log",
            encoding='utf-8'
        )
        daily_file_handler.setLevel(log_level)  # Full verbosity for daily file

        latest_file_handler = logging.FileHandler(
            log_dir / "trading_app_latest.log",
            encoding='utf-8'
        )
        latest_file_handler.setLevel(logging.DEBUG)  # Maximum verbosity for latest file

        # Create and set formatter for all handlers
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - [%(funcName)s:%(lineno)d] - %(message)s'
        )
        console_handler.setFormatter(formatter)
        daily_file_handler.setFormatter(formatter)
        latest_file_handler.setFormatter(formatter)

        # Configure root logger
        logging.basicConfig(
            level=logging.DEBUG,  # Set root logger to capture all levels
            handlers=[console_handler, daily_file_handler, latest_file_handler]
        )

        # Set specific log levels for noisy libraries
        logging.getLogger('aiohttp').setLevel(logging.WARNING)
        logging.getLogger('urllib3').setLevel(logging.WARNING)

    def _initialize_services(self):
        """Initialize all trading services."""
        try:
            self.logger.info("Initializing trading services...")

            # Core services
            self.alpaca_service = AlpacaService(API_KEY, API_SECRET, BASE_URL)
            self.position_repo = TradePositionRepository()
            self._repo_initialized = False

            self.candlestick_service = CandleStickBarService(DATABASE_PATH)
            self.order_execution_service = OrderExecutionService(
                webhook_url=TRADERPOST_URL
            )

            # Advanced services
            self.trade_monitor = TradeMonitor(
                db_path=DATABASE_PATH,
                alpaca_service=self.alpaca_service,
                order_service=self.order_execution_service,
                candlestick_service=self.candlestick_service,
                logger=self.logger
            )

            self.scanner_service = ScannerService(
                ticker_file_path=TICKERS_FILE,
                candlestick_service=self.candlestick_service,
                order_execution_service=self.order_execution_service
            )
            self.input_generator = IntraDayScreenerInputGeneratorService(
                ticker_file_path="data/input_to_screener.txt",
                master_list_path="c:/source/datacollector/ticker_list.txt",
                logger=self.logger
            )
            self.ema_screener = IntraDayEMAScreenerService(
                input_file_path="data/input_to_screener.txt",
                ticker_file_path=TICKERS_FILE,
                max_concurrent=20,
                logger=self.logger
            )
            self.logger.info("All trading services initialized successfully")

        except Exception as e:
            self.logger.error(f"Failed to initialize services: {e}")
            raise RuntimeError(f"Service initialization failed: {e}") from e

    def _setup_signal_handlers(self):
        """Setup signal handlers for graceful shutdown."""

        def signal_handler(signum, frame):
            signal_name = signal.Signals(signum).name
            self.logger.info(f"Received {signal_name} signal, initiating shutdown...")
            self.shutdown()

        # Register handlers for common termination signals
        for sig in [signal.SIGTERM, signal.SIGINT]:
            signal.signal(sig, signal_handler)

        # Handle SIGHUP for log rotation
        if hasattr(signal, 'SIGHUP'):
            signal.signal(signal.SIGHUP, lambda s, f: self.logger.info("Received SIGHUP - log rotation"))

    def start_event_loop(self):
        """Start dedicated event loop in separate thread."""

        def run_event_loop():
            self.loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self.loop)

            try:
                self.logger.debug("Event loop thread started")
                self.loop.run_forever()
            except Exception as e:
                self.logger.error(f"Event loop error: {e}")
            finally:
                self.loop.close()
                self.logger.debug("Event loop closed")

        self.loop_thread = threading.Thread(
            target=run_event_loop,
            daemon=True,
            name='AsyncEventLoop'
        )
        self.loop_thread.start()

        # Wait for loop to be ready
        timeout = 10
        start_time = time_func()
        while self.loop is None and (time_func() - start_time) < timeout:
            sleep(1)

        if self.loop is None:
            raise RuntimeError("Failed to start event loop within timeout")

        self.logger.info("Event loop started successfully")

    def stop_event_loop(self):
        """Stop the event loop gracefully."""
        if self.loop and not self.loop.is_closed():
            self.loop.call_soon_threadsafe(self.loop.stop)
            self.logger.debug("Event loop stop requested")

    def run_async(self, coro, timeout: int = 30):
        """Run coroutine in the background event loop with timeout."""
        if not self.loop or self.loop.is_closed():
            raise RuntimeError("Event loop is not running")

        future = asyncio.run_coroutine_threadsafe(coro, self.loop)
        try:
            return future.result(timeout=timeout)
        except asyncio.TimeoutError:
            self.logger.error(f"Async operation timed out after {timeout}s")
            raise

    async def _ema_screener_loop(self):
        """Background EMA screener loop with dynamic schedule."""
        self.logger.info("EMA Screener loop started")

        # Log schedule info
        schedule_info = self.ema_screener.get_schedule_info()
        self.logger.info(f"📅 EMA Screener schedule: {schedule_info['total_scans']} scans/day")
        self.logger.info(f"   Phase 1 (5-min): {schedule_info['phase1_count']} scans from 6:44-7:59")
        self.logger.info(f"   Phase 2 (15-min): {schedule_info['phase2_count']} scans from 8:14-12:59")

        while not self.shutdown_event.is_set():
            try:
                # Get next scheduled time
                next_scan = self.ema_screener.get_next_download_time()
                pst = pytz.timezone('US/Pacific')
                now = datetime.now(pst)

                sleep_seconds = (next_scan - now).total_seconds()

                if sleep_seconds > 0:
                    self.logger.info(f"📡 Next EMA scan at {next_scan.strftime('%H:%M:%S')} "
                                     f"(in {sleep_seconds:.0f}s)")

                    # Wait with periodic shutdown checks
                    while sleep_seconds > 0 and not self.shutdown_event.is_set():
                        await asyncio.sleep(min(30, sleep_seconds))
                        sleep_seconds -= 30

                # Run scan if not shutting down and in market hours
                if not self.shutdown_event.is_set() and self.ema_screener.is_market_hours():
                    await self.ema_screener.download_and_update()

            except asyncio.CancelledError:
                self.logger.info("EMA Screener loop cancelled")
                break
            except Exception as e:
                self.logger.error(f"Error in EMA screener loop: {e}")
                await asyncio.sleep(60)
    async def start_background_services(self):
        """Start all background services."""
        try:
            if not self._repo_initialized:
                await self.position_repo.initialize()
                self._repo_initialized = True
            self.logger.info("Starting background services...")

            # Start trade monitor
            await self.trade_monitor.start_monitoring()
            self.logger.info("✓ Trade monitor started")

            # Start scanner task
            self.scanner_task = asyncio.create_task(self._scanner_loop())
            self.logger.info("✓ Scanner service started")

            # Start periodic status reporting
            self.status_task = asyncio.create_task(self._status_reporter_loop())
            self.logger.info("✓ Status reporter started")

            # Initialize Input Generator
            await self.input_generator.initialize()
            self.logger.info("✓ Input Generator initialized")

            # Start Input Generator task
            self.input_generator_task = asyncio.create_task(self._input_generator_loop())
            self.logger.info("✓ Input Generator service started (runs at 6:35 AM)")

            # Initialize EMA screener
            await self.ema_screener.initialize()
            self.logger.info("✓ EMA Screener initialized")

            # Start EMA screener task
            self.ema_screener_task = asyncio.create_task(self._ema_screener_loop())
            self.logger.info("✓ EMA Screener service started")

            self.logger.info("All background services started successfully")

        except Exception as e:
            self.logger.error(f"Failed to start background services: {e}")
            raise

    async def stop_background_services(self):
        """Stop all background services gracefully."""
        try:
            self.logger.info("Stopping background services...")

            # Stop status reporter
            if self.status_task and not self.status_task.done():
                self.status_task.cancel()
                try:
                    await self.status_task
                except asyncio.CancelledError:
                    pass
            self.logger.info("✓ Status reporter stopped")

            # Stop scanner
            if self.scanner_task and not self.scanner_task.done():
                self.scanner_task.cancel()
                try:
                    await self.scanner_task
                except asyncio.CancelledError:
                    pass
            self.logger.info("✓ Scanner service stopped")

            # Stop trade monitor
            await self.trade_monitor.stop_monitoring()
            self.logger.info("✓ Trade monitor stopped")

            # Stop EMA screener
            if self.ema_screener_task and not self.ema_screener_task.done():
                self.ema_screener_task.cancel()
                try:
                    await self.ema_screener_task
                except asyncio.CancelledError:
                    pass
            await self.ema_screener.cleanup()
            self.logger.info("✓ EMA Screener stopped")

            # Stop Input Generator
            if self.input_generator_task and not self.input_generator_task.done():
                self.input_generator_task.cancel()
                try:
                    await self.input_generator_task
                except asyncio.CancelledError:
                    pass
            await self.input_generator.cleanup()
            self.logger.info("✓ Input Generator stopped")

            self.logger.info("All background services stopped successfully")

        except Exception as e:
            self.logger.error(f"Error stopping background services: {e}")

    async def _input_generator_loop(self):
        """Background input generator loop - runs at 6:35 AM PST."""
        self.logger.info("Input Generator loop started (scheduled for 6:35 AM PST)")

        while not self.shutdown_event.is_set():
            try:
                next_run = self.input_generator.get_next_download_time()
                pst = pytz.timezone('US/Pacific')
                now = datetime.now(pst)

                sleep_seconds = (next_run - now).total_seconds()

                if sleep_seconds > 0:
                    self.logger.info(f"📅 Next input generation at {next_run.strftime('%H:%M:%S')} "
                                     f"(in {sleep_seconds / 3600:.1f} hours)")

                    while sleep_seconds > 0 and not self.shutdown_event.is_set():
                        await asyncio.sleep(min(60, sleep_seconds))
                        sleep_seconds -= 60

                if not self.shutdown_event.is_set() and self.input_generator._should_run_today():
                    await self.input_generator.download_and_update()

            except asyncio.CancelledError:
                self.logger.info("Input Generator loop cancelled")
                break
            except Exception as e:
                self.logger.error(f"Error in input generator loop: {e}")
                await asyncio.sleep(60)
    async def wait_for_next_scan(self):
        """Wait until the next exact scan time"""
        next_scan_time = self._get_next_scan_time()
        pst = pytz.timezone('US/Pacific')
        now = datetime.now(pst)

        sleep_seconds = (next_scan_time - now).total_seconds()

        if sleep_seconds > 0:
            self.logger.info(f"Next scan scheduled for: {next_scan_time.strftime('%Y-%m-%d %H:%M:%S %Z')}")
            self.logger.info(f"Waiting {sleep_seconds:.1f} seconds ({sleep_seconds / 3600:.1f} hours)...")

            # For very long waits, check periodically if shutdown was requested
            while sleep_seconds > 60 and not self.shutdown_event.is_set():
                await asyncio.sleep(min(60, sleep_seconds))
                sleep_seconds -= 60

            if sleep_seconds > 0 and not self.shutdown_event.is_set():
                await asyncio.sleep(sleep_seconds)
        else:
            self.logger.warning(f"Next scan time is in the past: {next_scan_time}, recalculating...")
            await asyncio.sleep(1)  # Brief pause before recalculating
    def _get_next_preload_time(self) -> datetime:
        """
        Get next preload time: always 6:40 AM PST on the next trading day.
        This ensures caches are warm before the first scan at 6:45.
        """
        pst = pytz.timezone('US/Pacific')
        now = datetime.now(pst)
        preload_time = now.replace(hour=6, minute=40, second=0, microsecond=0)

        # If we're already past 6:40 today, target tomorrow
        if now >= preload_time:
            preload_time += timedelta(days=1)

        # Skip weekends
        while preload_time.weekday() > 4:
            preload_time += timedelta(days=1)

        return preload_time

    async def _scanner_loop(self):
        """Background scanner loop with market hours awareness and preloading."""
        self.logger.info("Scanner loop started")

        preloaded_today = False

        while not self.shutdown_event.is_set():
            try:
                pst = pytz.timezone('US/Pacific')
                now = datetime.now(pst)
                today_str = now.strftime('%Y-%m-%d')

                # Reset preload flag on new day
                if preloaded_today and self._preload_date != today_str:
                    preloaded_today = False

                # --- Preload phase: target 6:40 AM PST daily ---
                if not preloaded_today:
                    preload_target = now.replace(hour=6, minute=40, second=0, microsecond=0)
                    is_before_preload_time = now < preload_target
                    is_trading_day = now.weekday() <= 4

                    if is_trading_day and is_before_preload_time:
                        # Wait until exactly 6:40 AM
                        sleep_to_preload = (preload_target - now).total_seconds()
                        self.logger.info(
                            f"⏳ Preload scheduled for 06:40:00 (in {sleep_to_preload:.0f}s)"
                        )
                        while sleep_to_preload > 60 and not self.shutdown_event.is_set():
                            await asyncio.sleep(min(60, sleep_to_preload))
                            sleep_to_preload -= 60
                        if sleep_to_preload > 0 and not self.shutdown_event.is_set():
                            await asyncio.sleep(sleep_to_preload)

                    elif is_trading_day and not is_before_preload_time:
                        # Past 6:40 but haven't preloaded yet (mid-day restart) — do it now
                        self.logger.info("📌 Past 6:40 AM, preloading immediately (late start)")

                    else:
                        # Weekend — wait for next trading day's 6:40
                        next_preload = self._get_next_preload_time()
                        sleep_seconds = (next_preload - now).total_seconds()
                        self.logger.info(
                            f"⏳ Weekend - preload scheduled for {next_preload.strftime('%A %H:%M')} "
                            f"(in {sleep_seconds / 3600:.1f} hours)"
                        )
                        while sleep_seconds > 60 and not self.shutdown_event.is_set():
                            await asyncio.sleep(min(60, sleep_seconds))
                            sleep_seconds -= 60
                        if sleep_seconds > 0 and not self.shutdown_event.is_set():
                            await asyncio.sleep(sleep_seconds)

                    if not self.shutdown_event.is_set():
                        self.logger.info("🔄 Starting data preload...")
                        await self.scanner_service.preload_data()
                        preloaded_today = True
                        self._preload_date = today_str
                        self.logger.info("✅ Data preload complete, ready for scan")

                # --- Scan phase: wait for exact scan time ---
                await self.wait_for_next_scan()

                if self._should_run_scan():
                    await self.scanner_service.scan_all_tickers()
                else:
                    self.logger.info("Outside trading hours after wait - this shouldn't happen")

            except KeyboardInterrupt:
                self.logger.info("Scanner stopped by user")
                break
            except Exception as e:
                self.logger.error(f"Error in scanner loop: {e}")
                await asyncio.sleep(60)



    async def _status_reporter_loop(self):
        """Periodic status reporting loop."""
        self.logger.info("Status reporter started")

        report_interval = 300  # 5 minutes

        while not self.shutdown_event.is_set():
            try:
                await asyncio.sleep(report_interval)
                if self.shutdown_event.is_set():
                    break

                await self._log_system_status()

            except asyncio.CancelledError:
                self.logger.info("Status reporter cancelled")
                break
            except Exception as e:
                self.logger.error(f"Error in status reporter: {e}")

    async def _log_system_status(self):
        """Log comprehensive system status."""
        try:
            # Get monitor status
            monitor_status = self.trade_monitor.get_status()

            # Get active positions
            active_positions = await self.trade_monitor.get_active_positions()

            # Get position statistics
            stats = await self.position_repo.get_position_statistics()
            today_stats = await self.position_repo.get_today_position_statistics()

            uptime = datetime.now() - self.startup_time

            status_msg = (
                f"📊 SYSTEM STATUS - Uptime: {str(uptime).split('.')[0]} | "
                f"Monitor: {monitor_status['state']} | "
                f"Active Positions: {len(active_positions)} | "
                f"Total Trades: {stats['total_trades']} | "
                f"Win Rate: {stats['win_rate']:.1f}% | "
                f"Total P&L: ${stats['total_pnl']:.2f}"
            )

            self.logger.info(status_msg)
            today_status_msg = (
                f"📊 TODAY STATUS - Closed Trades: {today_stats['closed_trades']} | "
                f"Active Positions: {len(active_positions)} | "
                f"Total Trades: {today_stats['total_trades']} | "
                f"Win Rate: {today_stats['win_rate']:.1f}% | "
                f"Total P&L: ${today_stats['total_pnl']:.2f}"
            )

            self.logger.info(today_status_msg)

            # Log individual active positions
            if active_positions:
                self.logger.info(f"📈 Active Positions:")
                for pos in active_positions:
                    current_price = getattr(pos, 'current_price', pos.entry_price)
                    pnl = self._calculate_pnl(pos, current_price)
                    self.logger.info(
                        f"  • {pos.symbol}: {pos.direction.value} {pos.quantity} @ ${pos.entry_price:.2f} "
                        f"(Current: ${current_price:.2f}, P&L: ${pnl:.2f})"
                    )

        except Exception as e:
            self.logger.error(f"Error logging system status: {e}")

    def _calculate_pnl(self, position, current_price: float) -> float:
        """Calculate P&L for a position."""
        if position.direction == TradeSide.LONG:
            return (current_price - position.entry_price) * position.quantity
        else:
            return (position.entry_price - current_price) * position.quantity

    def _get_next_scan_time(self) -> datetime:
        """Calculate the next scan time (every 15 minutes during market hours)."""
        pst = pytz.timezone('US/Pacific')
        now = datetime.now(pst)

        # Market hours: 6:45 AM - 12:05 PM PST
        base_time = now.replace(hour=6, minute=45, second=0, microsecond=0)
        end_time = now.replace(hour=12, minute=5, second=10, microsecond=0)

        # If we're past today's market hours, move to next trading day
        if now > end_time:
            next_day = now + timedelta(days=1)
            base_time = next_day.replace(hour=6, minute=45, second=0, microsecond=0)
            base_time = self._get_next_trading_day(base_time)
            return base_time  # Return the start of next trading day

        # If we're before market open today
        if now < base_time:
            return base_time

        # We're within today's market hours - find next 15-minute interval
        current_minutes = now.hour * 60 + now.minute
        base_minutes = base_time.hour * 60 + base_time.minute

        intervals_passed = (current_minutes - base_minutes) // 5
        next_interval_minutes = base_minutes + (intervals_passed + 1) * 5

        next_hour = next_interval_minutes // 60
        next_minute = next_interval_minutes % 60

        next_scan_time = now.replace(hour=next_hour, minute=next_minute, second=0, microsecond=0)

        # If the next interval would be past market hours, move to next trading day
        if next_scan_time > end_time:
            next_day = now + timedelta(days=1)
            next_scan_time = next_day.replace(hour=6, minute=45, second=0, microsecond=0)
            next_scan_time = self._get_next_trading_day(next_scan_time)

        return next_scan_time

    def _get_next_trading_day(self, dt: datetime) -> datetime:
        """Get next trading day (skip weekends)."""
        while dt.weekday() > 4:  # Saturday = 5, Sunday = 6
            dt += timedelta(days=1)
        return dt.replace(hour=6, minute=45, second=0, microsecond=0)

    def _should_run_scan(self) -> bool:
        """Check if scanner should run based on market hours."""
        pst = pytz.timezone('US/Pacific')
        now = datetime.now(pst)
        current_time = now.time()
        current_weekday = now.weekday()

        # Only run on weekdays
        if current_weekday > 4:
            return False

        # Market hours: 6:45 AM - 12:45 PM PST
        start_time = time(6, 45, 0)
        end_time = time(12, 45, 0)

        return start_time <= current_time <= end_time

    def run(self):
        """Main application run method."""
        try:
            self.logger.info("🚀 Starting Trading Console Application")
            self.logger.info(f"📍 Database: {DATABASE_PATH}")
            self.logger.info(f"📊 Tickers file: {TICKERS_FILE}")
            self.logger.info(f"🔗 Webhook URL: {TRADERPOST_URL}")

            # Start event loop
            self.start_event_loop()

            # Start background services
            self.run_async(self.start_background_services())

            self.is_running = True
            self.logger.info("✅ All services started - Application running")
            self.logger.info(f"LAST TRADING DAY IN SETTINGS --- {LAST_TRADING_DAY} ")
            # Keep main thread alive and responsive
            while not self.shutdown_event.is_set():
                sleep(1)

        except KeyboardInterrupt:
            self.logger.info("👋 Application interrupted by user")
        except Exception as e:
            self.logger.error(f"💥 Application error: {e}", exc_info=True)
            return 1
        finally:
            if self.is_running:
                self.shutdown()

        return 0

    def shutdown(self):
        """Shutdown the application gracefully."""
        if self.shutdown_event.is_set():
            return  # Already shutting down

        self.logger.info("🛑 Initiating application shutdown...")
        self.shutdown_event.set()

        try:
            # Stop background services
            if self.is_running:
                self.run_async(self.stop_background_services(), timeout=45)

                # Close order execution service
                self.run_async(self.order_execution_service.aclose(), timeout=10)

            # Stop event loop
            self.stop_event_loop()

            # Wait for event loop thread to finish
            if self.loop_thread and self.loop_thread.is_alive():
                self.loop_thread.join(timeout=5)


            self.is_running = False
            self.logger.info("✅ Application shutdown completed successfully")

        except Exception as e:
            self.logger.error(f"❌ Error during shutdown: {e}")

    def get_status(self) -> Dict[str, Any]:
        """Get comprehensive application status."""
        try:
            uptime = datetime.now() - self.startup_time

            status = {
                'application': {
                    'status': 'running' if self.is_running else 'stopped',
                    'uptime_seconds': int(uptime.total_seconds()),
                    'uptime_formatted': str(uptime).split('.')[0],
                    'startup_time': self.startup_time.isoformat(),
                    'shutdown_requested': self.shutdown_event.is_set()
                },
                'services': {
                    'event_loop': {
                        'running': self.loop is not None and not self.loop.is_closed(),
                        'thread_alive': self.loop_thread is not None and self.loop_thread.is_alive()
                    },
                    'trade_monitor': self.trade_monitor.get_status() if hasattr(self, 'trade_monitor') else {},
                    'scanner': {
                        'active': self.scanner_task is not None and not self.scanner_task.done(),
                        'market_hours': self._should_run_scan(),
                        'next_scan': self._get_next_scan_time().isoformat()
                    },
                    'ema_screener': {
                        'active': self.ema_screener_task is not None and not self.ema_screener_task.done(),
                        'status': self.ema_screener.get_status() if hasattr(self, 'ema_screener') else {},
                        'schedule': self.ema_screener.get_schedule_info() if hasattr(self, 'ema_screener') else {}
                    }
                },
                'timestamp': datetime.now().isoformat()
            }

            return status

        except Exception as e:
            self.logger.error(f"Error getting status: {e}")
            return {'error': str(e), 'timestamp': datetime.now().isoformat()}


def main():
    """Main entry point."""
    app = TradingConsoleApplication()

    try:
        return app.run()
    except Exception as e:
        logging.error(f"Fatal error: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())