import asyncio
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, time
from decimal import Decimal, ROUND_HALF_UP
from enum import Enum
from typing import Dict, List, Optional, Callable, Any
import aiohttp
from dataclasses import dataclass
import signal
import sys
import pytz

from services.alpaca_service import AlpacaService
from data.models import TradePosition, TradeDirection, ExitReason
from data.position_respository import TradePositionRepository
from services.candle_models import ZigZagSignalType
from services.enhanced_order_flow_analyzer import EnhancedOrderFlowAnalyzer
from services.order_execution_service import OrderExecutionService
from services.candlestick_bars_service import CandleStickBarService
from services.daily_stats_service import DailyStatsService, DailyStats
from config.settings import (
    EXIT_ALL_TIME, BREAK_EVEN_FACTOR, DATABASE_PATH, DO_BREAK_EVEN, PARTIAL_AT_R, PARTIAL_FRACTION, DO_PARTIAL_TP,
                BREAK_EVEN_AT_R, BREAK_EVEN_USE_CASH, BREAK_EVEN_UNLOCK_FACTOR, BREAK_EVEN_OFFSET_R,
                TRAIL_AT_R, EMA_BUFFER_ATR, ATR_MULT, TRAIL_USE_EMA8, TRAIL_USE_ATR, TRAIL_USE_SWING, TRAIL_CHOOSE, USE_LEGACY_TRAIL_LOGIC
)
from services.order_flow_analyzer import EntryQuality


class MonitoringState(Enum):
    """Enum for monitoring states."""
    STOPPED = "stopped"
    STARTING = "starting"
    RUNNING = "running"
    STOPPING = "stopping"
    ERROR = "error"


class ExitConditionType(Enum):
    """Types of exit conditions."""
    STOP_LOSS = "stop_loss"
    TARGET = "target"
    TRAILING_STOP = "trailing_stop"
    TIMEOUT = "timeout"
    MANUAL = "manual"


@dataclass
class MonitoringMetrics:
    """Metrics for monitoring performance."""
    positions_checked: int = 0
    price_updates: int = 0
    exit_conditions_triggered: int = 0
    errors: int = 0
    last_check_time: Optional[datetime] = None
    average_check_duration: float = 0.0
    monitoring_cycles: int = 0
    database_queries: int = 0


class TradeMonitorError(Exception):
    """Base exception for TradeMonitor errors."""
    pass


class MonitoringServiceError(TradeMonitorError):
    """Raised when monitoring service encounters an error."""
    pass


class PositionUpdateError(TradeMonitorError):
    """Raised when position update fails."""
    pass


class ExitExecutionError(TradeMonitorError):
    """Raised when exit execution fails."""
    pass


class TradeMonitor:
    """
    Production-grade trade monitoring service without caching.

    Provides real-time monitoring of trading positions with:
    - Robust error handling and recovery
    - Performance monitoring and metrics
    - Circuit breaker pattern for external services
    - Graceful shutdown handling
    - Comprehensive logging
    - Direct database access for real-time accuracy
    """

    def __init__(
            self,
            db_path: str,
            alpaca_service: AlpacaService,
            order_service: OrderExecutionService,
            candlestick_service: CandleStickBarService,
            logger: Optional[logging.Logger] = None,
            config: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize the trade monitor.

        Args:
            db_path: Path to database file
            alpaca_service: Service for market data
            order_service: Service for order execution
            logger: Optional logger instance
            config: Optional configuration dictionary
        """
        self.alpaca_service = alpaca_service
        self.order_service = order_service
        self.candlestick_service = candlestick_service
        self.daily_stats_service = DailyStatsService(DATABASE_PATH)
        self.logger = logger or self._setup_default_logger()
        self._repo_initialized = False
        # Configuration with defaults
        self.config = {
            'check_interval': 10,  # seconds
            'max_concurrent_checks': 50,
            'retry_attempts': 3,
            'retry_delay': 1.0,
            'circuit_breaker_threshold': 5,
            'circuit_breaker_timeout': 60,
            'price_precision': 2,
            'enable_metrics': True,
            'graceful_shutdown_timeout': 30,
            'database_query_timeout': 10
        }
        if config:
            self.config.update(config)

        # Initialize repository
        # Initialize repository
        try:
            self.position_repo = TradePositionRepository( self.logger)
            # Initialize the async repository
            asyncio.run(self.position_repo.initialize())
        except Exception as e:
            self.logger.error(f"Failed to initialize position repository: {e}")
            raise TradeMonitorError(f"Repository initialization failed: {e}") from e

        # State management
        self.state = MonitoringState.STOPPED
        self.monitoring_task: Optional[asyncio.Task] = None
        self._shutdown_event = asyncio.Event()
        self._circuit_breaker_count = 0
        self._circuit_breaker_reset_time: Optional[datetime] = None

        # Metrics
        self.metrics = MonitoringMetrics()

        # Session management
        self._session: Optional[aiohttp.ClientSession] = None
        self._session_timeout = aiohttp.ClientTimeout(total=30, connect=10)

        # Setup signal handlers for graceful shutdown
        self._setup_signal_handlers()

        self.logger.info("TradeMonitor initialized successfully (no cache)")

    def _setup_default_logger(self) -> logging.Logger:
        """Set up default logger."""
        logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - [%(funcName)s:%(lineno)d] - %(message)s'
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)
            logger.setLevel(logging.INFO)
        return logger

    def _setup_signal_handlers(self):
        """Setup signal handlers for graceful shutdown."""
        if sys.platform != 'win32':
            for sig in (signal.SIGTERM, signal.SIGINT):
                asyncio.get_event_loop().add_signal_handler(
                    sig, lambda: asyncio.create_task(self.stop_monitoring())
                )

    @asynccontextmanager
    async def _get_session(self):
        """Context manager for aiohttp session."""
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=self._session_timeout)

        try:
            yield self._session
        except Exception:
            # Don't close session on individual request failures
            raise

    async def _close_session(self):
        """Close aiohttp session."""
        if self._session and not self._session.closed:
            await self._session.close()
            self._session = None

    def _is_circuit_breaker_open(self) -> bool:
        """Check if circuit breaker is open."""
        if self._circuit_breaker_reset_time is None:
            return False

        if datetime.now() >= self._circuit_breaker_reset_time:
            self._circuit_breaker_count = 0
            self._circuit_breaker_reset_time = None
            self.logger.info("Circuit breaker reset")
            return False

        return True

    def _increment_circuit_breaker(self):
        """Increment circuit breaker failure count."""
        self._circuit_breaker_count += 1
        if self._circuit_breaker_count >= self.config['circuit_breaker_threshold']:
            timeout_seconds = self.config['circuit_breaker_timeout']
            self._circuit_breaker_reset_time = datetime.now() + timedelta(seconds=timeout_seconds)
            self.logger.warning(f"Circuit breaker opened for {timeout_seconds} seconds")

    async def _retry_async(self, func: Callable, *args, **kwargs) -> Any:
        """Retry async function with exponential backoff."""
        last_exception = None

        for attempt in range(self.config['retry_attempts']):
            try:
                return await func(*args, **kwargs)
            except Exception as e:
                last_exception = e
                if attempt < self.config['retry_attempts'] - 1:
                    delay = self.config['retry_delay'] * (2 ** attempt)
                    self.logger.warning(f"Attempt {attempt + 1} failed, retrying in {delay}s: {e}")
                    await asyncio.sleep(delay)
                else:
                    self.logger.error(f"All {self.config['retry_attempts']} attempts failed: {e}")

        raise last_exception

    def _round_price(self, price: float) -> Decimal:
        """Round price to configured precision."""
        precision = self.config['price_precision']
        decimal_price = Decimal(str(price))
        return decimal_price.quantize(
            Decimal('0.' + '0' * precision),
            rounding=ROUND_HALF_UP
        )

    async def get_active_positions(self) -> List[TradePosition]:
        """Get active positions directly from database."""
        try:
            positions = await self.position_repo.get_active_positions()
            self.metrics.database_queries += 1
            return positions
        except Exception as e:
            self.logger.error(f"Failed to get active positions: {e}")
            raise TradeMonitorError(f"Failed to get active positions: {e}") from e

    async def get_all_positions(self) -> List[TradePosition]:
        """Get all positions directly from database."""
        try:
            positions = await self.position_repo.get_all_positions()
            self.metrics.database_queries += 1
            return positions
        except Exception as e:
            self.logger.error(f"Failed to get all positions: {e}")
            raise TradeMonitorError(f"Failed to get all positions: {e}") from e

    async def start_monitoring(self) -> bool:
        """Start the monitoring service."""
        if self.state in [MonitoringState.RUNNING, MonitoringState.STARTING]:
            self.logger.warning("Monitoring already running or starting")
            return False

        self.state = MonitoringState.STARTING
        self.logger.info("Starting trade monitoring service...")

        try:
            # Initialize repository if not already done
            if not self._repo_initialized:
                await self.position_repo.initialize()
                self._repo_initialized = True

            # Reset shutdown event
            self._shutdown_event.clear()

            # Start monitoring task
            self.monitoring_task = asyncio.create_task(self._monitoring_loop())
            self.state = MonitoringState.RUNNING

            self.logger.info("Trade monitoring started successfully")
            return True

        except Exception as e:
            self.state = MonitoringState.ERROR
            self.logger.error(f"Failed to start monitoring: {e}")
            raise MonitoringServiceError(f"Failed to start monitoring: {e}") from e

    async def stop_monitoring(self, timeout: Optional[float] = None) -> bool:
        """
        Stop the monitoring service gracefully.

        Args:
            timeout: Maximum time to wait for shutdown

        Returns:
            bool: True if stopped successfully
        """
        if self.state == MonitoringState.STOPPED:
            return True

        self.state = MonitoringState.STOPPING
        timeout = timeout or self.config['graceful_shutdown_timeout']

        self.logger.info("Stopping trade monitoring service...")

        try:
            # Signal shutdown
            self._shutdown_event.set()

            # Wait for monitoring task to complete
            if self.monitoring_task:
                try:
                    await asyncio.wait_for(self.monitoring_task, timeout=timeout)
                except asyncio.TimeoutError:
                    self.logger.warning("Monitoring task did not stop within timeout, cancelling...")
                    self.monitoring_task.cancel()
                    try:
                        await self.monitoring_task
                    except asyncio.CancelledError:
                        pass

            # Close session
            await self._close_session()

            if self._repo_initialized:
                await self.position_repo.close()
                self._repo_initialized = False

            self.state = MonitoringState.STOPPED
            self.logger.info("Trade monitoring stopped successfully")
            return True

        except Exception as e:
            self.state = MonitoringState.ERROR
            self.logger.error(f"Error stopping monitoring: {e}")
            return False

    async def _monitoring_loop(self):
        """Main monitoring loop."""


        while not self._shutdown_event.is_set():
            cycle_start = datetime.now()
            # self.logger.debug("Monitoring loop starting new cycle")
            try:
                if self._is_circuit_breaker_open():
                    self.logger.warning("Circuit breaker is open, skipping monitoring cycle")
                    await asyncio.sleep(self.config['check_interval'])
                    continue

                await self._monitoring_cycle()
                self.metrics.monitoring_cycles += 1

                # Update metrics
                cycle_duration = (datetime.now() - cycle_start).total_seconds()
                self.metrics.average_check_duration = (
                        (self.metrics.average_check_duration * (self.metrics.monitoring_cycles - 1) + cycle_duration)
                        / self.metrics.monitoring_cycles
                )
                self.metrics.last_check_time = datetime.now()

                # Log periodic status
                if self.metrics.monitoring_cycles % 60 == 0:  # Every 10 minutes at 10s intervals
                    await self._log_status()

            except Exception as e:
                self.metrics.errors += 1
                self._increment_circuit_breaker()
                self.logger.error(f"Error in monitoring cycle: {e}", exc_info=True)

            # Wait for next cycle
            elapsed = (datetime.now() - cycle_start).total_seconds()
            sleep_time = max(0, self.config['check_interval'] - elapsed)

            try:
                await asyncio.wait_for(
                    self._shutdown_event.wait(),
                    timeout=sleep_time
                )
                break  # Shutdown requested
            except asyncio.TimeoutError:
                continue  # Normal cycle timing

    async def _monitoring_cycle(self):
        """Execute one monitoring cycle."""
        try:
            # self.logger.debug("Monitoring cycle Starting")
            # Get active positions directly from database
            positions = await self.get_active_positions()

            if not positions:
                return

            self.logger.debug(f"Checking {len(positions)} active positions")

            # Create semaphore for concurrent operations
            semaphore = asyncio.Semaphore(self.config['max_concurrent_checks'])

            # Process positions concurrently
            tasks = [
                self._check_position_with_semaphore(semaphore, position)
                for position in positions
            ]

            results = await asyncio.gather(*tasks, return_exceptions=True)

            # Count successful checks
            successful_checks = sum(1 for result in results if not isinstance(result, Exception))
            self.metrics.positions_checked += successful_checks

            # Log any exceptions
            for i, result in enumerate(results):
                if isinstance(result, Exception):
                    self.logger.error(f"Error checking position {positions[i].symbol}: {result}")

        except Exception as e:
            self.logger.error(f"Error in monitoring cycle: {e}")
            raise

    async def _check_position_with_semaphore(self, semaphore: asyncio.Semaphore, position: TradePosition):
        """Check single position with semaphore control."""
        async with semaphore:
            return await self._check_single_position(position)

    async def _check_single_position(self, position: TradePosition):
        """Check and update a single position."""
        try:
            # Update current price
            await self._update_position_price(position)

            # Check exit conditions
            await self._check_exit_conditions(position)

        except Exception as e:
            self.logger.error(f"Error checking position {position.symbol}: {e}")
            raise PositionUpdateError(f"Failed to check position {position.symbol}: {e}") from e

    async def _update_position_price(self, position: TradePosition):
        """Update position with current market price."""
        try:
            async with self._get_session() as session:
                quote_data = await self._retry_async(
                    self.alpaca_service.get_last_trade_async,
                    session,
                    position.symbol
                )

                if quote_data and 'p' in quote_data:
                    current_price = float(quote_data['p'])
                    position.current_price = current_price

                    # Update price extremes for trailing stops
                    if position.direction == TradeDirection.LONG:
                        position.highest_price = max(
                            getattr(position, 'highest_price', position.entry_price),
                            current_price
                        )
                    else:
                        position.lowest_price = min(
                            getattr(position, 'lowest_price', position.entry_price),
                            current_price
                        )

                    self.metrics.price_updates += 1

                else:
                    self.logger.warning(f"No quote data available for {position.symbol}")

        except Exception as e:
            self.logger.error(f"Failed to update price for {position.symbol}: {e}")
            raise

    async def _check_exit_conditions(self, position: TradePosition):
        """Check if position should be exited."""
        if not position.is_active or not hasattr(position, 'current_price') or position.current_price <= 0:
            return

        current_price = position.current_price

        if self._should_exit_time(position):
            exit_reason = ExitReason.TIME_EXIT
            await self._execute_exit(position, exit_reason, current_price)

        # Check stop loss
        elif position.stop_loss and self._should_exit_stop_loss(position, current_price):
            exit_reason = ExitReason.STOP_LOSS
            await self._execute_exit(position, exit_reason, current_price)

        # Check target
        elif position.target and self._should_exit_target(position, current_price):
            exit_reason = ExitReason.TARGET
            await self._execute_exit(position, exit_reason, current_price)

        # elif self._should_run_scan_every_15():
        #     do_exit = await self._should_exit_technical_on_15(position, current_price)
        #
        #     if do_exit:
        #         exit_reason = ExitReason.TECHNICAL_EXIT
        #         await self._execute_exit(position, exit_reason, current_price)
        #     exit_reason = None
        #     daily_stats = self.daily_stats_service.get_day_stats(LAST_TRADING_DAY, position.symbol)
        #     if self._should_run_scan_every_5():
        #
        #         do_exit = await self._should_exit_technical_on_5(position, current_price, daily_stats)
        #     #     daily_stats = self.daily_stats_service.get_day_stats(LAST_TRADING_DAY, position.symbol)
        #     #     self.logger.debug(f"Checking {position.symbol} is running")
        #     #     do_exit = await self._should_exit_technical_on_5(position, current_price, daily_stats)
        #     if do_exit == False:
        #         if self._should_run_scan_every_15():
        #             self.logger.debug(f"Checking {position.symbol} is running")
        #             do_exit = await self._should_exit_technical_on_15(position, current_price, daily_stats)


        # if do_exit:
        #     await self._execute_exit(position, exit_reason, current_price)
        if USE_LEGACY_TRAIL_LOGIC:
            await self._update_position_stop_price(position)
        else:
            await self._update_position_stop_price_v2(position)

    async def _update_position_stop_price(self, position:TradePosition):
        """Update position stop price for trailing stops."""
        try:
            if not position.is_active or not hasattr(position, 'current_price') or position.current_price <= 0:
                return

            current_price = position.current_price
            # Extract entry candle low from report_bag
            # entry_candle_low = position.report_bag.get("entry_candle", {}).get("low")

            f = abs(position.entry_price - position.initial_stop_loss)
            break_even_1 = BREAK_EVEN_FACTOR * f
            break_even_price_1 = position.entry_price + break_even_1 if position.direction == TradeDirection.LONG else position.entry_price - break_even_1

            if not DO_BREAK_EVEN:
                return

            if position.direction == TradeDirection.LONG and current_price > break_even_price_1:
                new_trailing_stop = position.entry_price - round(f/2,2)  # Move stop to half the initial risk
                if position.stop_loss is None or new_trailing_stop > position.stop_loss:
                    position.stop_loss = new_trailing_stop
                    self.logger.info(f"Updated trailing stop for {position.symbol} to ${position.stop_loss:.2f}")
                    # Update in database
                    await self.position_repo.update_position_stop_loss(position.request_id, position.stop_loss)
                    self.metrics.database_queries += 1

            # elif position.direction == TradeDirection.SHORT and position.trailing_stop_pct:
            #     new_trailing_stop = position.lowest_price * (1 + position.trailing_stop_pct / 100)
            #     if position.stop_loss is None or new_trailing_stop < position.stop_loss:
            #         position.stop_loss = new_trailing_stop
            #         self.logger.info(f"Updated trailing stop for {position.symbol} to ${position.stop_loss:.2f}")



        except Exception as e:
            self.logger.error(f"Failed to update trailing stop for {position.symbol}: {e}")
            raise

    async def _update_position_stop_price_v2(self, position: TradePosition):
        """Adaptive exit policy for 15-min strategy:
           - 1.2R: optional partial (1/3)
           - 1.5R: move stop to breakeven (R-based) OR when cash PnL >= initial risk (cash-based)
           - 2.0R: start trailing under prior 15-min swing (long) / above prior swing (short)
        """
        try:
            if not position.is_active or position.current_price <= 0:
                return

            r_now = self._current_r_multiple(position)
            rps = self._risk_per_share(position)
            if rps <= 0:
                return

            # ---------- 1) Partial at 1.2R ----------
            if DO_PARTIAL_TP and (not position.partial_taken_r1_2) and r_now >= PARTIAL_AT_R and position.quantity >= 2:
                await self._maybe_take_partial(position, PARTIAL_FRACTION)

            # ---------- 2) Breakeven at 1.5R OR when cash PnL covers initial risk ----------
            if DO_BREAK_EVEN and (not position.moved_to_breakeven):
                move_to_be = False

                # R-based trigger (preferred)
                if r_now >= BREAK_EVEN_AT_R:
                    move_to_be = True

                # Cash-risk aware trigger (optional / additive)
                if BREAK_EVEN_USE_CASH:
                    # Unrealized PnL in cash terms
                    if position.direction == TradeDirection.LONG:
                        unreal = (position.current_price - position.entry_price) * position.quantity
                    else:
                        unreal = (position.entry_price - position.current_price) * position.quantity
                    if unreal >= BREAK_EVEN_UNLOCK_FACTOR * self._risk_amount(position):
                        move_to_be = True

                if move_to_be:
                    new_stop = self._breakeven_price(position, offset_r=BREAK_EVEN_OFFSET_R)
                    # Only improve stop
                    if position.direction == TradeDirection.LONG:
                        if position.stop_loss is None or new_stop > position.stop_loss:
                            position.stop_loss = new_stop
                    else:
                        if position.stop_loss is None or new_stop < position.stop_loss:
                            position.stop_loss = new_stop
                    position.moved_to_breakeven = True
                    await self.position_repo.update_position_stop_loss(position.request_id, position.stop_loss, position.moved_to_breakeven)
                    self.metrics.database_queries += 1

                    self.logger.info(f"{position.symbol}: moved stop to BE @ {position.stop_loss}")

                    # ---------- 3) Trail at 2.0R (EMA8 + 1.5*ATR + optional swing) ----------
            if r_now >= TRAIL_AT_R:
                # Pull enough 15m bars to compute ATR & EMA

                try:
                    candles = await self.candlestick_service.get_15min_bars(position.symbol)
                except Exception:
                    candles = None

                if candles and len(candles) >= 3:
                    last, prev = candles[-1], candles[-2]
                    closes = [c.close for c in candles]
                    highs = [c.high for c in candles]
                    lows = [c.low for c in candles]

                    atr_val = last.atr
                    ema8_val = last.ema8

                    # Candidate 1: EMA8 trail (with small ATR buffer)
                    ema_buffer = (EMA_BUFFER_ATR or 0.0) * (atr_val if atr_val == atr_val else 0.0)  # NaN-safe
                    if position.direction == TradeDirection.LONG:
                        ema_trail = ema8_val - ema_buffer
                    else:
                        ema_trail = ema8_val + ema_buffer

                    # Candidate 2: ATR trail (close ± ATR_MULT*ATR)
                    if position.direction == TradeDirection.LONG:
                        atr_trail = closes[-1] - (ATR_MULT * atr_val if atr_val == atr_val else 0.0)
                    else:
                        atr_trail = closes[-1] + (ATR_MULT * atr_val if atr_val == atr_val else 0.0)

                    # Candidate 3: prior swing (your earlier logic using last two bars)
                    swing_trail = None
                    if TRAIL_USE_SWING and len(candles) >= 2:

                        if position.direction == TradeDirection.LONG:
                            swing_trail = min(last.low, prev.low)
                        else:
                            swing_trail = max(last.high, prev.high)

                    # Choose the trailing stop according to policy
                    candidates = []
                    if TRAIL_USE_EMA8 and ema8_val == ema8_val:  # NaN check
                        candidates.append(("ema8", ema_trail))
                    if TRAIL_USE_ATR and atr_val == atr_val:
                        candidates.append(("atr", atr_trail))
                    if TRAIL_USE_SWING and swing_trail is not None:
                        candidates.append(("swing", swing_trail))

                    if candidates:
                        if position.direction == TradeDirection.LONG:
                            # tightest = highest stop (most protective)
                            chosen_name, chosen_stop = max(candidates,
                                                           key=lambda kv: kv[1]) if TRAIL_CHOOSE == "tightest" else {
                                "ema8_only": candidates[0],
                                "atr_only": candidates[1] if len(candidates) > 1 else candidates[0],
                                "swing_only": ("swing", swing_trail)
                            }.get(TRAIL_CHOOSE, max(candidates, key=lambda kv: kv[1]))
                            chosen_stop = float(self._round_price(chosen_stop))
                            if position.stop_loss is None or chosen_stop > position.stop_loss:
                                position.stop_loss = chosen_stop
                                await self.position_repo.update_position_stop_loss(position.request_id,
                                                                                   position.stop_loss, position.moved_to_breakeven)
                                self.metrics.database_queries += 1
                                self.logger.info(
                                    f"{position.symbol}: trail (LONG) via {chosen_name} -> {position.stop_loss}")
                        else:
                            # tightest = lowest stop for shorts
                            chosen_name, chosen_stop = min(candidates,
                                                           key=lambda kv: kv[1]) if TRAIL_CHOOSE == "tightest" else {
                                "ema8_only": candidates[0],
                                "atr_only": candidates[1] if len(candidates) > 1 else candidates[0],
                                "swing_only": ("swing", swing_trail)
                            }.get(TRAIL_CHOOSE, min(candidates, key=lambda kv: kv[1]))
                            chosen_stop = float(self._round_price(chosen_stop))
                            if position.stop_loss is None or chosen_stop < position.stop_loss:
                                position.stop_loss = chosen_stop
                                await self.position_repo.update_position_stop_loss(position.request_id,
                                                                                   position.stop_loss, position.moved_to_breakeven)
                                self.metrics.database_queries += 1
                                self.logger.info(
                                    f"{position.symbol}: trail (SHORT) via {chosen_name} -> {position.stop_loss}")


        except Exception as e:
            self.logger.error(f"Failed to update trailing/breakeven for {position.symbol}: {e}")
            raise
    def _should_exit_time(self, position: TradePosition) -> bool:
        """Check if position should be exited due to configured time."""
        exit_time_str = EXIT_ALL_TIME

        if not exit_time_str:
            return False

        try:
            # Parse exit time (format: "HH:MM")
            exit_hour, exit_minute = map(int, exit_time_str.split(':'))

            # Get current PST time
            import pytz
            pst = pytz.timezone('US/Pacific')
            current_pst = datetime.now(pst)
            current_time = current_pst.time()

            # Create exit time object
            from datetime import time as datetime_time
            exit_time = datetime_time(exit_hour, exit_minute)

            return current_time >= exit_time

        except (ValueError, AttributeError) as e:
            self.logger.error(f"Invalid exit_time_pst format '{exit_time_str}'. Use HH:MM format: {e}")
            return False

    async def _should_exit_technical_on_15(self, position: TradePosition, current_price: float ) -> bool:
        """
        Check if position should be exited based on 15-minute technical conditions.
        Only runs after 25 minutes from position entry time.

        Args:
            position: The trading position to check
            current_price: Current market price

        Returns:
            bool: True if technical exit conditions are met
        """
        try:


            # Add your 15-minute technical analysis logic here
            # Get 5-minute bars (need at least 2 bars for the pattern)
            candles = await self.candlestick_service.get_15min_bars(position.symbol, limit=75)
            if not candles or len(candles) < 2:
                self.logger.debug(f"{position.symbol}: Insufficient 5-min bars for technical analysis")
                return False

            # ofa = EnhancedOrderFlowAnalyzer()
            # ofa_result = ofa.analyze_order_flow_pattern(candles)
            # trd_score = ofa.calculate_trade_score(candles, ofa_result)
            #
            # if trd_score.primary_direction == 'short' and trd_score.entry_quality in (EntryQuality.GOOD,EntryQuality.EXCELLENT) and trd_score.confidence >= 80:
            #     return True


            # Get the last two bars
            current_bar = candles[-1]
            prev_bar = candles[-2]
            day_open = position.report_bag.get('day_open')

            if  current_bar.vwap > current_bar.close :
                return True

            if  day_open > current_bar.close :
                return True
        except Exception as e:
            self.logger.error(f"Error in 15-min technical exit check for {position.symbol}: {e}")
            return False

    async def _should_exit_technical_on_5(self, position: TradePosition, current_price: float, daily_stats: DailyStats) -> bool:
        """
        Check if position should be exited based on technical conditions.

        Looks for:
        1. Red bar with at least 45% body and 15% or less bottom wick
        2. Followed by zigzag top signal with less than 15% bottom wick

        Args:
            position: The trading position to check
            current_price: Current market price

        Returns:
            bool: True if technical exit conditions are met
        """
        try:
            # Get 5-minute bars (need at least 2 bars for the pattern)
            candles = await self.candlestick_service.get_5min_bars(position.symbol, limit=200)

            if not candles or len(candles) < 2:
                self.logger.debug(f"{position.symbol}: Insufficient 5-min bars for technical analysis")
                return False
            ofa = EnhancedOrderFlowAnalyzer()
            ofa_result = ofa.analyze_order_flow_pattern(candles)
            trd_score = ofa.calculate_trade_score(candles, ofa_result)

            if trd_score.primary_direction == 'short' and trd_score.entry_quality in (EntryQuality.GOOD,
                                                                                      EntryQuality.EXCELLENT) and trd_score.confidence >= 80:
                return True
                # Get the last two bars
            current_bar = candles[-1]
            prev_bar = candles[-2]

            current_bar_red = self._is_red_bar_with_body_and_wick(current_bar)
            prev_bar_red = self._is_red_bar_with_body_and_wick(prev_bar)

            has_current_bar_z_signal = current_bar.zSignal is not None and current_bar.zSignal.signal_type == ZigZagSignalType.TOP
            has_prev_bar_z_signal = prev_bar.zSignal is not None and prev_bar.zSignal
            # json_str = position.report_bag
            # data = json.loads(json_str)
            ib_high = position.report_bag.get('ib_high')
            ib_low = position.report_bag.get('ib_low')

            first_resistance_check = False
            second_resistance_check = False
            is_exit_signal = False
            ib_high_resistance_check = False
            if ib_high and ib_low:
                first_resistance = ib_high + (ib_high - ib_low)
                second_resistance = first_resistance + (ib_high - ib_low)

                # ib_high_resistance_check = (self._range_check(current_bar.close, ib_high, current_bar.high, 0, 10)
                #             or self._range_check(prev_bar.close, ib_high, prev_bar.high, 0, 10))

                first_resistance_check = (self._range_check(current_bar.close, first_resistance, current_bar.high, 0, 10  )
                                          or self._range_check(prev_bar.close, first_resistance, prev_bar.high, 0, 10  ))
                second_resistance_check = (self._range_check(current_bar.close, second_resistance, current_bar.high, 0, 10)
                            or self._range_check(prev_bar.close, second_resistance, prev_bar.high, 0, 10))

                if position.entry_price > ib_high + (ib_high - ib_low)/2 and position.entry_price < first_resistance:
                    is_exit_signal = has_current_bar_z_signal and (second_resistance_check)
                else:
                    is_exit_signal = has_current_bar_z_signal and (first_resistance_check or second_resistance_check)


            # is_exit_signal = has_current_bar_z_signal and (first_resistance_check or second_resistance_check)# or ib_high_resistance_check)
            if is_exit_signal == False:
                is_exit_signal = has_prev_bar_z_signal and current_bar_red and (first_resistance_check or second_resistance_check)

            return is_exit_signal

        except Exception as e:
            self.logger.error(f"Error in technical exit check for {position.symbol}: {e}")
            return False

    def _range_check(self, low: float, mid: float, high: float, above_mid_threshold: float,
                    below_mid_threshold: float = None) -> bool:
        """
        Returns True if both:
          - Percentage above 'mid' is greater than above_mid_threshold
          - Percentage below 'mid' is greater than below_mid_threshold

        Args:
            low: Lower bound value
            mid: Middle reference value
            high: Upper bound value
            above_mid_threshold: Minimum percentage required above mid
            below_mid_threshold: Minimum percentage required below mid (defaults to above_mid_threshold if None)

        Returns:
            bool: True if both threshold conditions are met, False otherwise
        """
        # Use above_mid_threshold as default for below_mid_threshold if not provided
        if below_mid_threshold is None:
            below_mid_threshold = above_mid_threshold

        if not (low <= mid <= high):
            return False

        total_range = high - low
        if total_range == 0:
            return False

        above_mid = (high - mid) / total_range * 100
        below_mid = (mid - low) / total_range * 100

        result = (above_mid > above_mid_threshold) and (below_mid > below_mid_threshold)

        return result
    def _is_red_bar_with_body_and_wick(self, candle) -> bool:
        """
        Check if candle is red with at least 45% body and 15% or less bottom wick.

        Args:
            candle: Candlestick data with open, high, low, close

        Returns:
            bool: True if conditions are met
        """
        try:
            # Must be a red/bearish candle
            if candle.close >= candle.open:
                return False

            total_range = candle.high - candle.low
            if total_range <= 0:
                return False

            # Calculate body size (open - close for red candle)
            body_size = candle.open - candle.close
            body_percentage = (body_size / total_range) * 100

            # Calculate bottom wick size
            bottom_wick = candle.close - candle.low
            bottom_wick_percentage = (bottom_wick / total_range) * 100

            # Check conditions: at least 45% body and 15% or less bottom wick
            has_strong_body = body_percentage >= 45.0
            has_small_bottom_wick = bottom_wick_percentage <= 15.0

            self.logger.debug(
                f"Red bar analysis - Body: {body_percentage:.1f}% (need ≥45%), "
                f"Bottom wick: {bottom_wick_percentage:.1f}% (need ≤15%), "
                f"Conditions met: {has_strong_body and has_small_bottom_wick}"
            )

            return has_strong_body and has_small_bottom_wick

        except Exception as e:
            self.logger.error(f"Error analyzing red bar: {e}")
            return False

    def _is_zigzag_top_with_small_wick(self, current_candle) -> bool:
        """
        Check if current candle represents a zigzag top signal with small bottom wick.

        A zigzag top is identified when the current high is higher than the previous
        few candles, indicating a potential reversal point.

        Args:
            current_candle: Current candlestick

        Returns:
            bool: True if zigzag top conditions are met
        """
        try:


            # Check bottom wick condition first
            total_range = current_candle.high - current_candle.low
            if total_range <= 0:
                return False

            bottom_wick = min(current_candle.open, current_candle.close) - current_candle.low
            bottom_wick_percentage = (bottom_wick / total_range) * 100

            has_small_bottom_wick = bottom_wick_percentage < 15.0

            #
            # Additional confirmation: current candle should show some rejection from the high
            # (i.e., it's not just a strong bullish candle)
            upper_shadow = current_candle.high - max(current_candle.open, current_candle.close)
            upper_shadow_percentage = (upper_shadow / total_range) * 100
            has_upper_rejection = upper_shadow_percentage > 10.0  # At least 10% upper shadow

            is_zigzag_top = (current_candle.zSignal is not None and current_candle.zSignal.signal_type == ZigZagSignalType.TOP ) and has_upper_rejection and has_small_bottom_wick

            self.logger.debug(
                f"Upper shadow: {upper_shadow_percentage:.1f}%, "
                f"Bottom wick: {bottom_wick_percentage:.1f}% (need <15%), "
                f"Zigzag top signal: {is_zigzag_top}"
            )
            return is_zigzag_top

        except Exception as e:
            self.logger.error(f"Error analyzing zigzag top: {e}")
            return False
    def _should_exit_stop_loss(self, position: TradePosition, current_price: float) -> bool:
        """Check if stop loss should trigger."""
        if position.direction == TradeDirection.LONG:
            return current_price <= position.stop_loss
        else:
            return current_price >= position.stop_loss

    def _should_exit_target(self, position: TradePosition, current_price: float) -> bool:
        """Check if target should trigger."""
        if position.direction == TradeDirection.LONG:
            return current_price >= position.target
        else:
            return current_price <= position.target

    def _should_run_scan_every_5(self) -> bool:
        """Check if scanner should run on 5-minute candle closes."""
        pst = pytz.timezone('US/Pacific')
        now = datetime.now(pst)
        current_time = now.time()

        # Market hours check
        if not (time(6, 30) <= current_time <= time(13, 0)):
            return False

        # Check if we're within 15 seconds after a 5-minute mark
        current_minute = now.minute
        current_second = now.second

        # Run at :00, :05, :10, :15, :20, :25, :30, :35, :40, :45, :50, :55
        is_five_minute_mark = current_minute % 5 == 0
        is_within_window = 0 <= current_second <= 15  # 15-second window after candle close

        return is_five_minute_mark and is_within_window

    def _should_run_scan_every_15(self) -> bool:
        """Check if scanner should run based on 15-minute intervals with 30-second windows."""
        pst = pytz.timezone('US/Pacific')
        now = datetime.now(pst)
        current_time = now.time()
        current_weekday = now.weekday()

        # Only run on weekdays
        if current_weekday > 4:
            self.logger.debug("Scanner disabled: Weekend")
            return False

        # Market hours: 6:45 AM - 12:50 PM PST
        start_time = time(6, 45, 0)
        end_time = time(12, 50, 0)

        if not (start_time <= current_time <= end_time):
            # self.logger.debug(f"Scanner disabled: Outside market hours ({current_time})")
            return False

        current_hour = now.hour
        current_minute = now.minute
        current_second = now.second

        # Calculate minutes since 6:45 AM
        start_minutes = 6 * 60 + 45  # 6:45 AM in minutes
        current_minutes = current_hour * 60 + current_minute
        minutes_elapsed = current_minutes - start_minutes

        # Check if we're at a 15-minute interval (0, 15, 30, 45 minutes from start)
        is_fifteen_minute_interval = minutes_elapsed % 15 == 0

        # Valid seconds: 10-40 seconds after the minute
        valid_seconds = 0 <= current_second <= 15

        is_valid_window = is_fifteen_minute_interval and valid_seconds

        if not is_valid_window:
            self.logger.debug(
                f"Scanner disabled: Outside 15-minute window "
                f"(Time: {current_time}, Minutes elapsed: {minutes_elapsed}, Second: {current_second})"
            )
            return False

        self.logger.debug(
            f"Scanner enabled: Valid 15-minute window "
            f"(Time: {current_time}, Minutes elapsed: {minutes_elapsed}, Second: {current_second})"
        )
        return True
    async def _execute_exit(self, position: TradePosition, reason: ExitReason, exit_price: float):
        """Execute position exit."""
        try:
            # Round exit price
            rounded_exit_price = float(self._round_price(exit_price))

            # Calculate P&L
            if position.direction == TradeDirection.LONG:
                pnl = (rounded_exit_price - position.entry_price) * position.quantity
            else:
                pnl = (position.entry_price - rounded_exit_price) * position.quantity

            self.logger.info(
                f"Exiting position {position.symbol}: {reason.value} at ${rounded_exit_price:.2f}, "
                f"P&L: ${pnl:.2f}"
            )

            # Execute order
            try:
                await self._retry_async(
                    self.order_service.exit,
                    position.symbol,
                    rounded_exit_price,
                    position.quantity
                )
            except Exception as e:
                self.logger.error(f"Failed to execute exit order for {position.symbol}: {e}")
                # Continue with database update even if order fails

            # Update position in database
            # Update position in database
            success = await self.position_repo.close_position(
                position.request_id,
                rounded_exit_price,
                reason,
                pnl
            )

            if success:
                self.metrics.exit_conditions_triggered += 1
                self.logger.info(f"Position {position.symbol} successfully closed in database")
            else:
                self.logger.error(f"Failed to update position {position.symbol} in database")
                raise ExitExecutionError(f"Database update failed for {position.symbol}")

        except Exception as e:
            self.logger.error(f"Failed to execute exit for {position.symbol}: {e}")
            raise ExitExecutionError(f"Exit execution failed: {e}") from e

    async def _log_status(self):
        """Log periodic status information."""
        # Get fresh count from database
        try:
            active_positions = await self.get_active_positions()
            active_count = len(active_positions)
        except Exception as e:
            self.logger.error(f"Error getting active positions count for status: {e}")
            active_count = 0

        status_msg = (
            f"Monitor Status - State: {self.state.value}, "
            f"Active Positions: {active_count}, "
            f"Cycles: {self.metrics.monitoring_cycles}, "
            f"Avg Duration: {self.metrics.average_check_duration:.2f}s, "
            f"Price Updates: {self.metrics.price_updates}, "
            f"Exits: {self.metrics.exit_conditions_triggered}, "
            f"Errors: {self.metrics.errors}, "
            f"DB Queries: {self.metrics.database_queries}"
        )

        self.logger.info(status_msg)

    def get_status(self) -> Dict[str, Any]:
        """Get current monitoring status."""
        return {
            'state': self.state.value,
            'metrics': {
                'monitoring_cycles': self.metrics.monitoring_cycles,
                'positions_checked': self.metrics.positions_checked,
                'price_updates': self.metrics.price_updates,
                'exit_conditions_triggered': self.metrics.exit_conditions_triggered,
                'errors': self.metrics.errors,
                'database_queries': self.metrics.database_queries,
                'last_check_time': self.metrics.last_check_time.isoformat() if self.metrics.last_check_time else None,
                'average_check_duration': self.metrics.average_check_duration
            },
            'circuit_breaker': {
                'is_open': self._is_circuit_breaker_open(),
                'failure_count': self._circuit_breaker_count,
                'reset_time': self._circuit_breaker_reset_time.isoformat() if self._circuit_breaker_reset_time else None
            },
            'database': {
                'path': str(self.position_repo.connection_string),
                'query_timeout': self.config['database_query_timeout']
            }
        }

    async def force_position_check(self, symbol: Optional[str] = None) -> Dict[str, Any]:
        """
        Force immediate check of positions.

        Args:
            symbol: Optional symbol to check specific position

        Returns:
            dict: Results of the check
        """
        try:
            positions = await self.get_active_positions()

            if symbol:
                positions = [p for p in positions if p.symbol == symbol]

            if not positions:
                return {'checked': 0, 'message': 'No positions found'}

            results = []
            for position in positions:
                try:
                    await self._check_single_position(position)
                    results.append({'symbol': position.symbol, 'status': 'checked'})
                except Exception as e:
                    results.append({'symbol': position.symbol, 'status': 'error', 'error': str(e)})

            return {
                'checked': len(results),
                'results': results,
                'timestamp': datetime.now().isoformat()
            }

        except Exception as e:
            self.logger.error(f"Failed to force position check: {e}")
            raise TradeMonitorError(f"Failed to force check: {e}") from e

    async def health_check(self) -> Dict[str, Any]:
        """Perform comprehensive health check."""
        health_status = {
            'status': 'healthy',
            'timestamp': datetime.now().isoformat(),
            'components': {}
        }

        try:
            # Check database
            # Check database connectivity
            try:
                positions = await self.get_active_positions()
                health_status['components']['database_connectivity'] = {
                    'status': 'healthy',
                    'active_positions_count': len(positions)
                }
            except Exception as e:
                health_status['components']['database_connectivity'] = {
                    'status': 'unhealthy',
                    'error': str(e)
                }

            # Check database
            db_health = await self.position_repo.health_check()
            health_status['components']['database'] = db_health

            # Check monitoring state
            health_status['components']['monitor'] = {
                'state': self.state.value,
                'is_running': self.state == MonitoringState.RUNNING,
                'circuit_breaker_open': self._is_circuit_breaker_open()
            }

            # Check session
            health_status['components']['session'] = {
                'is_open': self._session is not None and not self._session.closed if self._session else False
            }

            # Check database connectivity
            try:
                positions = await self.get_active_positions()
                health_status['components']['database_connectivity'] = {
                    'status': 'healthy',
                    'active_positions_count': len(positions)
                }
            except Exception as e:
                health_status['components']['database_connectivity'] = {
                    'status': 'unhealthy',
                    'error': str(e)
                }

            # Overall health assessment
            component_statuses = [comp.get('status', 'unknown') for comp in health_status['components'].values()]

            if 'unhealthy' in component_statuses:
                health_status['status'] = 'unhealthy'
            elif self.state == MonitoringState.ERROR or self._is_circuit_breaker_open():
                health_status['status'] = 'degraded'
            elif self.state != MonitoringState.RUNNING:
                health_status['status'] = 'stopped'

        except Exception as e:
            health_status['status'] = 'unhealthy'
            health_status['error'] = str(e)

        return health_status

    async def get_position_by_symbol(self, symbol: str) -> List[TradePosition]:
        """Get positions for a specific symbol."""
        try:
            positions = await self.position_repo.get_active_positions(symbol)
            self.metrics.database_queries += 1
            return positions
        except Exception as e:
            self.logger.error(f"Failed to get positions for {symbol}: {e}")
            raise TradeMonitorError(f"Failed to get positions for {symbol}: {e}") from e

    # --- helpers: risk, R-multiple, direction-safe ops ---

    def _risk_per_share(self, p: TradePosition) -> float:
        if p.initial_risk_per_share and p.initial_risk_per_share > 0:
            return p.initial_risk_per_share
        if p.initial_stop_loss is None:
            return 0.0
        rps = abs(p.entry_price - p.initial_stop_loss)
        p.initial_risk_per_share = rps
        return rps

    def _risk_amount(self, p: TradePosition) -> float:
        if p.initial_risk_amount and p.initial_risk_amount > 0:
            return p.initial_risk_amount
        rps = self._risk_per_share(p)
        amt = rps * max(0, p.quantity)
        p.initial_risk_amount = amt
        return amt

    def _current_r_multiple(self, p: TradePosition) -> float:
        rps = self._risk_per_share(p)
        if rps <= 0 or p.current_price <= 0:
            return 0.0
        move = (p.current_price - p.entry_price) if p.direction == TradeDirection.LONG else (
                    p.entry_price - p.current_price)
        return move / rps

    def _breakeven_price(self, p: TradePosition, offset_r: float = 0.0) -> float:
        rps = self._risk_per_share(p)
        offset = offset_r * rps
        be = p.entry_price + (offset if p.direction == TradeDirection.LONG else -offset)
        return float(self._round_price(be))

    async def _maybe_take_partial(self, p: TradePosition, fraction: float) -> None:
        """Take a partial at market (or limit via order_service.exit), then update DB quantity."""
        try:
            qty = max(1, int(round(p.quantity * fraction)))
            if qty >= p.quantity:  # protect against full close
                qty = p.quantity // 3 or 1
            if qty <= 0:
                return

            # execute partial
            exit_px = float(self._round_price(p.current_price))
            await self._retry_async(self.order_service.cancel_and_sell, p.symbol, exit_px, qty)

            # reduce position quantity in DB + memory
            # if hasattr(self.position_repo, "reduce_position_quantity"):
            #     await self.position_repo.reduce_position_quantity(p.request_id, qty, realized_price=exit_px)
            #     self.metrics.database_queries += 1
            # else:
            # Fallback: adjust in-memory; persist stop if method missing
            p.quantity -= qty

            p.partial_taken_r1_2 = True
            p.stop_loss = self._breakeven_price(p, offset_r=0.5)
            await self.position_repo.reduce_position_quantity(p.request_id, qty, p.stop_loss, p.partial_taken_r1_2)

            self.logger.info(f"{p.symbol}: Partial {qty} @ {exit_px} (fraction={fraction})")
        except Exception as e:
            self.logger.error(f"{p.symbol}: partial exit failed: {e}")
            # continue without partial

    async def __aenter__(self):
        """Async context manager entry."""
        await self.start_monitoring()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        await self.stop_monitoring()

    def __repr__(self) -> str:
        """String representation of the service."""
        return f"TradeMonitor(state={self.state.value}')"


