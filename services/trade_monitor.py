import asyncio
import json
import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, time
from decimal import Decimal, ROUND_HALF_UP
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Callable, Any, Tuple

import aiohttp
import pytz
import signal
import sys

from services.alpaca_service import AlpacaService
from data.models import TradePosition, TradeSide, ExitReason, PositionPhase
from data.position_respository import TradePositionRepository
from services.order_execution_service import OrderExecutionService
from services.candlestick_bars_service import CandleStickBarService
from services.daily_stats_service import DailyStatsService
from config.settings import (
    EXIT_ALL_TIME,
    DATABASE_PATH,
    DO_PARTIAL_TP, PARTIAL_AT_R, PARTIAL_FRACTION,
    DO_BREAK_EVEN, BREAK_EVEN_AT_R, BREAK_EVEN_OFFSET_R,
    DO_TRAIL, TRAIL_AT_R,
    EMA_BUFFER_ATR, ATR_MULT,
    TRAIL_USE_EMA8, TRAIL_USE_ATR, TRAIL_USE_SWING, TRAIL_CHOOSE
)


# --------------------------------------------------------------------------------------
# Enums
# --------------------------------------------------------------------------------------

class MonitoringState(Enum):
    STOPPED = "stopped"
    STARTING = "starting"
    RUNNING = "running"
    STOPPING = "stopping"
    ERROR = "error"


class ExitConditionType(Enum):
    STOP_LOSS = "stop_loss"
    TARGET = "target"
    TRAILING_STOP = "trailing_stop"
    TIMEOUT = "timeout"
    MANUAL = "manual"
    TECHNICAL = "technical"


# PositionPhase is imported from data.models


# --------------------------------------------------------------------------------------
# Phase Transition Event for Logging
# --------------------------------------------------------------------------------------

@dataclass
class PhaseTransitionEvent:
    """Captures all context around a phase transition for logging/analysis."""
    timestamp: datetime
    symbol: str
    request_id: str
    direction: str

    # Phase info
    from_phase: str
    to_phase: str
    trigger_reason: str

    # Price context
    entry_price: float
    current_price: float
    stop_loss: Optional[float]
    target: Optional[float]

    # R metrics
    current_r: float
    mfe_r: float
    mae_r: float
    peak_r: float

    # Risk info
    risk_per_share: float
    quantity: int

    # Time context
    time_in_trade_minutes: float

    # Action taken
    action: str  # e.g., "stop_updated", "partial_taken", "exit_triggered"
    new_stop: Optional[float] = None
    partial_qty: Optional[int] = None

    # Additional context
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_log_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for structured logging."""
        return {
            "event_type": "phase_transition",
            "timestamp": self.timestamp.isoformat(),
            "symbol": self.symbol,
            "request_id": self.request_id,
            "direction": self.direction,
            "from_phase": self.from_phase,
            "to_phase": self.to_phase,
            "trigger_reason": self.trigger_reason,
            "entry_price": self.entry_price,
            "current_price": self.current_price,
            "stop_loss": self.stop_loss,
            "target": self.target,
            "current_r": round(self.current_r, 3),
            "mfe_r": round(self.mfe_r, 3),
            "mae_r": round(self.mae_r, 3),
            "peak_r": round(self.peak_r, 3),
            "risk_per_share": round(self.risk_per_share, 4),
            "quantity": self.quantity,
            "time_in_trade_minutes": round(self.time_in_trade_minutes, 1),
            "action": self.action,
            "new_stop": self.new_stop,
            "partial_qty": self.partial_qty,
            "extra": self.extra,
        }

    def to_log_string(self) -> str:
        """Human-readable log string."""
        stop_str = f"${self.stop_loss:.2f}" if self.stop_loss is not None else "None"
        return (
            f"[PHASE] {self.symbol} | {self.from_phase} → {self.to_phase} | "
            f"Trigger: {self.trigger_reason} | "
            f"R={self.current_r:+.2f} (MFE={self.mfe_r:.2f}, MAE={self.mae_r:.2f}, Peak={self.peak_r:.2f}) | "
            f"Price=${self.current_price:.2f} (Entry=${self.entry_price:.2f}) | "
            f"Stop={stop_str} | "
            f"Time={self.time_in_trade_minutes:.0f}min | "
            f"Action: {self.action}"
        )


@dataclass
class StopUpdateEvent:
    """Captures stop loss updates for logging."""
    timestamp: datetime
    symbol: str
    request_id: str
    phase: str

    old_stop: Optional[float]
    new_stop: float
    reason: str  # e.g., "protect_be", "trail_swing", "trail_atr", "giveback_control"

    current_price: float
    current_r: float
    peak_r: float

    trail_candidates: Optional[List[Tuple[str, float]]] = None
    chosen_method: Optional[str] = None

    def to_log_string(self) -> str:
        old = f"${self.old_stop:.2f}" if self.old_stop is not None else "None"
        candidates_str = ""
        if self.trail_candidates:
            candidates_str = " | Candidates: " + ", ".join(
                f"{name}=${val:.2f}" for name, val in self.trail_candidates
            )

        return (
            f"[STOP] {self.symbol} | {self.phase} | "
            f"{old} → ${self.new_stop:.2f} | "
            f"Reason: {self.reason} | "
            f"R={self.current_r:+.2f} (Peak={self.peak_r:.2f}) | "
            f"Price=${self.current_price:.2f}"
            f"{candidates_str}"
        )


# --------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------

@dataclass
class MonitoringMetrics:
    positions_checked: int = 0
    price_updates: int = 0
    exit_conditions_triggered: int = 0
    errors: int = 0
    last_check_time: Optional[datetime] = None
    average_check_duration: float = 0.0
    monitoring_cycles: int = 0
    database_queries: int = 0

    # Phase transition metrics
    phase_transitions: int = 0
    prove_to_protect: int = 0
    protect_to_trail: int = 0
    early_invalidations: int = 0
    partials_taken: int = 0
    stop_updates: int = 0


# --------------------------------------------------------------------------------------
# Exceptions
# --------------------------------------------------------------------------------------

class TradeMonitorError(Exception):
    pass


class MonitoringServiceError(TradeMonitorError):
    pass


class PositionUpdateError(TradeMonitorError):
    pass


class ExitExecutionError(TradeMonitorError):
    pass


# --------------------------------------------------------------------------------------
# TradeMonitor (State Machine with Phase Logging)
# --------------------------------------------------------------------------------------

class TradeMonitor:
    """
    Production-grade trade monitoring service with state machine and comprehensive logging.

    Features:
    - 3-phase position management: PROVE → PROTECT → TRAIL
    - MFE/MAE tracking in R-multiples
    - Early invalidation (stagnation, bad path)
    - Structure-first trailing with ATR/EMA options
    - Detailed phase transition logging for analysis
    """

    DEFAULTS: Dict[str, Any] = {
        "check_interval": 10,
        "max_concurrent_checks": 50,
        "retry_attempts": 3,
        "retry_delay": 1.0,
        "circuit_breaker_threshold": 5,
        "circuit_breaker_timeout": 60,
        "price_precision": 2,
        "enable_metrics": True,
        "graceful_shutdown_timeout": 30,
        "database_query_timeout": 10,

        # Phase thresholds (R)
        "protect_at_r": 0.75,
        "trail_at_r": 1.75,

        # Early invalidation (PROVE)
        "prove_stagnation_minutes": 20,
        "prove_min_r_by_timeout": 0.15,
        "prove_badpath_mae_r": 0.75,
        "prove_badpath_mfe_r": 0.25,

        # Profit lock (PROTECT)
        "protect_stop_offset_r": -0.10,
        "protect_partial_at_r": 1.20,
        "protect_partial_fraction": 0.33,

        # Giveback control (TRAIL)
        "max_giveback_from_peak_r": 0.75,
        "swing_lookback_bars": 2,
        "swing_atr_buffer": 0.30,
        "atr_multiple": 1.50,
        "ema_atr_buffer": 0.30,

        # Trailing config (defaults; we override at runtime via regime)
        "trail_timeframe": "15m",
        "trail_candle_limit": 75,
        "use_structure_first": True,
        "trail_choose": "tightest",
        "enable_ema_clamp": True,
        "enable_atr_candidate": True,
        "enable_swing_candidate": True,

        # Logging
        "log_phase_transitions": True,
        "log_stop_updates": True,
        "log_all_r_updates": False,  # Very verbose - disable in prod
    }

    TIGHT_CONFIG: Dict[str, Any] = {
        "check_interval": 10,
        "max_concurrent_checks": 50,
        "retry_attempts": 3,
        "retry_delay": 1.0,
        "circuit_breaker_threshold": 5,
        "circuit_breaker_timeout": 60,
        "price_precision": 2,
        "enable_metrics": True,
        "graceful_shutdown_timeout": 30,
        "database_query_timeout": 10,

        "protect_at_r": 0.60,
        "trail_at_r": 1.50,

        "prove_stagnation_minutes": 15,
        "prove_min_r_by_timeout": 0.20,
        "prove_badpath_mae_r": 0.60,
        "prove_badpath_mfe_r": 0.25,

        "protect_stop_offset_r": -0.05,  # closer to BE
        "protect_partial_at_r": 1.00,
        "protect_partial_fraction": 0.33,

        "swing_atr_buffer": 0.25,
        "atr_multiple": 1.30,
        "ema_atr_buffer": 0.25,

        "max_giveback_from_peak_r": 0.60,
        "swing_lookback_bars": 2,

        # Trailing config (defaults; we override at runtime via regime)
        "trail_timeframe": "15m",
        "trail_candle_limit": 75,
        "use_structure_first": True,
        "trail_choose": "tightest",
        "enable_ema_clamp": True,
        "enable_atr_candidate": True,
        "enable_swing_candidate": True,

        # Logging
        "log_phase_transitions": True,
        "log_stop_updates": True,
        "log_all_r_updates": False,  # Very verbose - disable in prod
    }

    LOOSE_CONFIG = {
        "check_interval": 10,
        "max_concurrent_checks": 50,
        "retry_attempts": 3,
        "retry_delay": 1.0,
        "circuit_breaker_threshold": 5,
        "circuit_breaker_timeout": 60,
        "price_precision": 2,
        "enable_metrics": True,
        "graceful_shutdown_timeout": 30,
        "database_query_timeout": 10,

        "protect_at_r": 0.90,
        "trail_at_r": 2.00,

        "prove_stagnation_minutes": 25,
        "prove_min_r_by_timeout": 0.10,
        "prove_badpath_mae_r": 0.90,
        "prove_badpath_mfe_r": 0.20,

        "protect_stop_offset_r": -0.20,  # give it room under BE
        "protect_partial_at_r": 1.50,
        "protect_partial_fraction": 0.25,

        "swing_atr_buffer": 0.40,
        "atr_multiple": 1.80,
        "ema_atr_buffer": 0.35,

        "max_giveback_from_peak_r": 0.90,
        "swing_lookback_bars": 2,

        # Trailing config (defaults; we override at runtime via regime)
        "trail_timeframe": "15m",
        "trail_candle_limit": 75,
        "use_structure_first": True,
        "trail_choose": "tightest",
        "enable_ema_clamp": True,
        "enable_atr_candidate": True,
        "enable_swing_candidate": True,

        # Logging
        "log_phase_transitions": True,
        "log_stop_updates": True,
        "log_all_r_updates": False,  # Very verbose - disable in prod
    }

    def __init__(
            self,
            db_path: str,
            alpaca_service: AlpacaService,
            order_service: OrderExecutionService,
            candlestick_service: CandleStickBarService,
            logger: Optional[logging.Logger] = None,
            config: Optional[Dict[str, Any]] = None,
    ):
        self.alpaca_service = alpaca_service
        self.order_service = order_service
        self.candlestick_service = candlestick_service
        self.daily_stats_service = DailyStatsService(DATABASE_PATH)
        self.logger = logger or self._setup_default_logger()

        # Separate logger for phase transitions
        self.phase_logger = self._setup_phase_logger()

        self.config = dict(self.DEFAULTS)
        if config:
            self.config.update(config)

        # Optional mapping from settings.py into state machine knobs (keeps single source of truth)
        # You can comment these out if you want config dict to fully control behavior.
        # if DO_BREAK_EVEN:
        #     if isinstance(BREAK_EVEN_AT_R, (int, float)) and BREAK_EVEN_AT_R > 0:
        #         self.config["protect_at_r"] = float(BREAK_EVEN_AT_R)
        #     if isinstance(BREAK_EVEN_OFFSET_R, (int, float)):
        #         self.config["protect_stop_offset_r"] = float(BREAK_EVEN_OFFSET_R)
        #
        # if isinstance(TRAIL_AT_R, (int, float)) and TRAIL_AT_R > 0:
        #     self.config["trail_at_r"] = float(TRAIL_AT_R)
        #
        # if isinstance(ATR_MULT, (int, float)) and ATR_MULT > 0:
        #     self.config["atr_multiple"] = float(ATR_MULT)
        #
        # if isinstance(EMA_BUFFER_ATR, (int, float)) and EMA_BUFFER_ATR >= 0:
        #     self.config["ema_atr_buffer"] = float(EMA_BUFFER_ATR)
        #
        # if isinstance(TRAIL_CHOOSE, str) and TRAIL_CHOOSE:
        #     self.config["trail_choose"] = TRAIL_CHOOSE

        # Repository init
        self._repo_initialized = False
        try:
            self.position_repo = TradePositionRepository(self.logger)
            asyncio.run(self.position_repo.initialize())
        except Exception as e:
            self.logger.error(f"Failed to initialize position repository: {e}")
            raise TradeMonitorError(f"Repository initialization failed: {e}") from e

        self.state = MonitoringState.STOPPED
        self.monitoring_task: Optional[asyncio.Task] = None
        self._shutdown_event = asyncio.Event()

        self._circuit_breaker_count = 0
        self._circuit_breaker_reset_time: Optional[datetime] = None

        self.metrics = MonitoringMetrics()

        # Phase transition history (in-memory buffer for recent events)
        self._phase_history: List[PhaseTransitionEvent] = []
        self._max_history_size = 1000

        self._session: Optional[aiohttp.ClientSession] = None
        self._session_timeout = aiohttp.ClientTimeout(total=30, connect=10)

        self._setup_signal_handlers()
        self.logger.info("TradeMonitor initialized (state machine with phase logging)")

    # ----------------------------------------------------------------------------------
    # Management Regime (5m until 8am PST, then 15m)
    # ----------------------------------------------------------------------------------

    def _regime_overrides(self) -> Dict[str, float]:
        """
        Runtime overrides by management regime.
        Pre-8am (5m) is wickier -> slightly looser buffers/multipliers to avoid chop.
        Post-8am (15m) is cleaner -> tighten back to defaults.
        """
        # tf = self._management_timeframe()
        # if tf == "5min":
        #     return {
        #         "trail_at_r": max(self.config["trail_at_r"], 1.90),
        #         "swing_atr_buffer": max(self.config["swing_atr_buffer"], 0.35),
        #         "atr_multiple": max(self.config["atr_multiple"], 1.60),
        #         # keep ema buffer but you may want to effectively disable EMA clamp early:
        #         "ema_atr_buffer": 0.0,
        #     }
        # return {
        #     "trail_at_r": self.config["trail_at_r"],
        #     "swing_atr_buffer": self.config["swing_atr_buffer"],
        #     "atr_multiple": self.config["atr_multiple"],
        #     "ema_atr_buffer": self.config["ema_atr_buffer"],
        # }

        tf = self._management_timeframe()
        if tf == "5min":
            return {
                "trail_at_r": 1.9,
                "swing_atr_buffer": 0.35,
                "atr_multiple": 1.6,
                "ema_atr_buffer": 0.0,  # effectively disables EMA clamp if you want
            }
        else:
            return {
                "trail_at_r": 1.75,
                "swing_atr_buffer": 0.30,
                "atr_multiple": 1.5,
                "ema_atr_buffer": 0.30,
            }

    # ----------------------------------------------------------------------------------
    # Logger Setup
    # ----------------------------------------------------------------------------------

    def _setup_default_logger(self) -> logging.Logger:
        logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                "%(asctime)s - %(name)s - %(levelname)s - [%(funcName)s:%(lineno)d] - %(message)s"
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)
            logger.setLevel(logging.INFO)
        return logger

    def _setup_phase_logger(self) -> logging.Logger:
        phase_logger = logging.getLogger(f"{__name__}.PhaseTransitions")
        if not phase_logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter("%(asctime)s - %(message)s")
            handler.setFormatter(formatter)
            phase_logger.addHandler(handler)
            phase_logger.setLevel(logging.INFO)
        return phase_logger

    def _setup_signal_handlers(self):
        if sys.platform != "win32":
            for sig in (signal.SIGTERM, signal.SIGINT):
                asyncio.get_event_loop().add_signal_handler(
                    sig, lambda: asyncio.create_task(self.stop_monitoring())
                )

    # ----------------------------------------------------------------------------------
    # Phase Transition Logging
    # ----------------------------------------------------------------------------------

    def _log_phase_transition(
            self,
            position: TradePosition,
            from_phase: PositionPhase,
            to_phase: PositionPhase,
            trigger_reason: str,
            action: str,
            new_stop: Optional[float] = None,
            partial_qty: Optional[int] = None,
            extra: Optional[Dict[str, Any]] = None,
    ):
        if not self.config["log_phase_transitions"]:
            return

        pst = pytz.timezone("US/Pacific")
        now = datetime.now(pst)

        entry_time = getattr(position, "entry_time", now)
        if isinstance(entry_time, datetime):
            time_in_trade = (now - entry_time).total_seconds() / 60
        else:
            time_in_trade = 0

        # Add timeframe context
        extra_payload = extra or {}
        extra_payload.setdefault("management_tf", self._management_timeframe())

        event = PhaseTransitionEvent(
            timestamp=now,
            symbol=position.symbol,
            request_id=str(getattr(position, "request_id", "unknown")),
            direction=position.direction.value if hasattr(position.direction, "value") else str(position.direction),
            from_phase=from_phase.value,
            to_phase=to_phase.value,
            trigger_reason=trigger_reason,
            entry_price=float(getattr(position, "entry_price", 0)),
            current_price=float(getattr(position, "current_price", 0)),
            stop_loss=float(position.stop_loss) if position.stop_loss is not None else None,
            target=float(position.target) if getattr(position, "target", None) else None,
            current_r=float(self._current_r_multiple(position)),
            mfe_r=float(getattr(position, "mfe_r", 0) or 0),
            mae_r=float(getattr(position, "mae_r", 0) or 0),
            peak_r=float(getattr(position, "peak_r", 0) or 0),
            risk_per_share=float(self._risk_per_share(position)),
            quantity=int(getattr(position, "quantity", 0)),
            time_in_trade_minutes=time_in_trade,
            action=action,
            new_stop=new_stop,
            partial_qty=partial_qty,
            extra=extra_payload,
        )

        self.phase_logger.info(event.to_log_string())

        self._phase_history.append(event)
        if len(self._phase_history) > self._max_history_size:
            self._phase_history = self._phase_history[-self._max_history_size:]

        self.metrics.phase_transitions += 1
        if from_phase == PositionPhase.PROVE and to_phase == PositionPhase.PROTECT:
            self.metrics.prove_to_protect += 1
        elif from_phase == PositionPhase.PROTECT and to_phase == PositionPhase.TRAIL:
            self.metrics.protect_to_trail += 1
        elif to_phase == PositionPhase.EXITED and trigger_reason in ("stagnation", "bad_path"):
            self.metrics.early_invalidations += 1

    def _log_stop_update(
            self,
            position: TradePosition,
            old_stop: Optional[float],
            new_stop: float,
            reason: str,
            candidates: Optional[List[Tuple[str, float]]] = None,
            chosen_method: Optional[str] = None,
    ):
        if not self.config["log_stop_updates"]:
            return

        pst = pytz.timezone("US/Pacific")
        phase_val = getattr(position, "phase", PositionPhase.PROVE.value)

        event = StopUpdateEvent(
            timestamp=datetime.now(pst),
            symbol=position.symbol,
            request_id=str(getattr(position, "request_id", "unknown")),
            phase=phase_val,
            old_stop=old_stop,
            new_stop=new_stop,
            reason=f"{reason} (tf={self._management_timeframe()})",
            current_price=float(getattr(position, "current_price", 0)),
            current_r=float(self._current_r_multiple(position)),
            peak_r=float(getattr(position, "peak_r", 0) or 0),
            trail_candidates=candidates,
            chosen_method=chosen_method,
        )

        self.phase_logger.info(event.to_log_string())
        self.metrics.stop_updates += 1

    def _log_early_invalidation(self, position: TradePosition, reason: str, details: Dict[str, Any]):
        r_now = self._current_r_multiple(position)
        mfe_r = getattr(position, "mfe_r", 0) or 0
        mae_r = getattr(position, "mae_r", 0) or 0

        self.phase_logger.warning(
            f"[EARLY_EXIT] {position.symbol} | Reason: {reason} | "
            f"R={r_now:+.2f} (MFE={mfe_r:.2f}, MAE={mae_r:.2f}) | "
            f"TF={self._management_timeframe()} | Details: {details}"
        )

        self._log_phase_transition(
            position,
            PositionPhase.PROVE,
            PositionPhase.EXITED,
            trigger_reason=reason,
            action="early_exit",
            extra=details,
        )

    def _log_partial_taken(self, position: TradePosition, qty: int, price: float, fraction: float):
        r_now = self._current_r_multiple(position)
        self.phase_logger.info(
            f"[PARTIAL] {position.symbol} | Qty={qty} @ ${price:.2f} | "
            f"Fraction={fraction:.0%} | R={r_now:+.2f} | TF={self._management_timeframe()}"
        )
        self.metrics.partials_taken += 1

    # ----------------------------------------------------------------------------------
    # Session Management
    # ----------------------------------------------------------------------------------

    @asynccontextmanager
    async def _get_session(self):
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=self._session_timeout)
        try:
            yield self._session
        finally:
            pass

    async def _close_session(self):
        if self._session and not self._session.closed:
            await self._session.close()
            self._session = None

    def _is_circuit_breaker_open(self) -> bool:
        if self._circuit_breaker_reset_time is None:
            return False
        if datetime.now() >= self._circuit_breaker_reset_time:
            self._circuit_breaker_count = 0
            self._circuit_breaker_reset_time = None
            self.logger.info("Circuit breaker reset")
            return False
        return True

    def _increment_circuit_breaker(self):
        self._circuit_breaker_count += 1
        if self._circuit_breaker_count >= self.config["circuit_breaker_threshold"]:
            timeout_seconds = self.config["circuit_breaker_timeout"]
            self._circuit_breaker_reset_time = datetime.now() + timedelta(seconds=timeout_seconds)
            self.logger.warning(f"Circuit breaker opened for {timeout_seconds} seconds")

    async def _retry_async(self, func: Callable, *args, **kwargs) -> Any:
        last_exception = None
        for attempt in range(self.config["retry_attempts"]):
            try:
                return await func(*args, **kwargs)
            except Exception as e:
                last_exception = e
                if attempt < self.config["retry_attempts"] - 1:
                    delay = self.config["retry_delay"] * (2 ** attempt)
                    self.logger.warning(f"Attempt {attempt + 1} failed, retrying in {delay}s: {e}")
                    await asyncio.sleep(delay)
                else:
                    self.logger.error(f"All {self.config['retry_attempts']} attempts failed: {e}")
        raise last_exception

    def _round_price(self, price: float) -> Decimal:
        precision = self.config["price_precision"]
        decimal_price = Decimal(str(price))
        return decimal_price.quantize(Decimal("0." + "0" * precision), rounding=ROUND_HALF_UP)

    # ----------------------------------------------------------------------------------
    # Repository Access
    # ----------------------------------------------------------------------------------

    async def get_active_positions(self) -> List[TradePosition]:
        try:
            positions = await self.position_repo.get_active_positions()
            self.metrics.database_queries += 1
            return positions
        except Exception as e:
            self.logger.error(f"Failed to get active positions: {e}")
            raise TradeMonitorError(f"Failed to get active positions: {e}") from e

    async def get_all_positions(self) -> List[TradePosition]:
        try:
            positions = await self.position_repo.get_all_positions()
            self.metrics.database_queries += 1
            return positions
        except Exception as e:
            self.logger.error(f"Failed to get all positions: {e}")
            raise TradeMonitorError(f"Failed to get all positions: {e}") from e

    # ----------------------------------------------------------------------------------
    # Monitoring Loop
    # ----------------------------------------------------------------------------------

    async def start_monitoring(self) -> bool:
        if self.state in [MonitoringState.RUNNING, MonitoringState.STARTING]:
            self.logger.warning("Monitoring already running or starting")
            return False

        self.state = MonitoringState.STARTING
        self.logger.info("Starting trade monitoring service...")

        try:
            if not self._repo_initialized:
                await self.position_repo.initialize()
                self._repo_initialized = True

            self._shutdown_event.clear()
            self.monitoring_task = asyncio.create_task(self._monitoring_loop())
            self.state = MonitoringState.RUNNING
            self.logger.info("Trade monitoring started successfully")
            return True

        except Exception as e:
            self.state = MonitoringState.ERROR
            self.logger.error(f"Failed to start monitoring: {e}")
            raise MonitoringServiceError(f"Failed to start monitoring: {e}") from e

    async def stop_monitoring(self, timeout: Optional[float] = None) -> bool:
        if self.state == MonitoringState.STOPPED:
            return True

        self.state = MonitoringState.STOPPING
        timeout = timeout or self.config["graceful_shutdown_timeout"]
        self.logger.info("Stopping trade monitoring service...")

        try:
            self._shutdown_event.set()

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
        while not self._shutdown_event.is_set():
            cycle_start = datetime.now()
            try:
                if self._is_circuit_breaker_open():
                    self.logger.warning("Circuit breaker is open, skipping monitoring cycle")
                    await asyncio.sleep(self.config["check_interval"])
                    continue

                await self._monitoring_cycle()
                self.metrics.monitoring_cycles += 1

                cycle_duration = (datetime.now() - cycle_start).total_seconds()
                self.metrics.average_check_duration = (
                        (self.metrics.average_check_duration * (self.metrics.monitoring_cycles - 1) + cycle_duration)
                        / self.metrics.monitoring_cycles
                )
                self.metrics.last_check_time = datetime.now()

                if self.metrics.monitoring_cycles % 60 == 0:
                    await self._log_status()

            except Exception as e:
                self.metrics.errors += 1
                self._increment_circuit_breaker()
                self.logger.error(f"Error in monitoring cycle: {e}", exc_info=True)

            elapsed = (datetime.now() - cycle_start).total_seconds()
            sleep_time = max(0, self.config["check_interval"] - elapsed)

            try:
                await asyncio.wait_for(self._shutdown_event.wait(), timeout=sleep_time)
                break
            except asyncio.TimeoutError:
                continue

    async def _monitoring_cycle(self):
        positions = await self.get_active_positions()
        if not positions:
            return

        semaphore = asyncio.Semaphore(self.config["max_concurrent_checks"])
        tasks = [self._check_position_with_semaphore(semaphore, p) for p in positions]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        successful = sum(1 for r in results if not isinstance(r, Exception))
        self.metrics.positions_checked += successful

        for i, r in enumerate(results):
            if isinstance(r, Exception):
                self.logger.error(f"Error checking position {positions[i].symbol}: {r}")

    async def _check_position_with_semaphore(self, semaphore: asyncio.Semaphore, position: TradePosition):
        async with semaphore:
            return await self._check_single_position(position)

    async def _check_single_position(self, position: TradePosition):
        try:
            await self._update_position_price_and_extremes(position)
            await self._check_exit_conditions(position)
        except Exception as e:
            self.logger.error(f"Error checking position {position.symbol}: {e}")
            raise PositionUpdateError(f"Failed to check position {position.symbol}: {e}") from e

    # ----------------------------------------------------------------------------------
    # Price Updates + MFE/MAE Tracking
    # ----------------------------------------------------------------------------------

    async def _update_position_price_and_extremes(self, position: TradePosition):
        """Update current price and track MFE/MAE in R-multiples using bar data for accuracy."""

        entry = getattr(position, "entry_price", None)
        entry_time = getattr(position, "entry_time", None)

        if entry is None:
            return

        # Ensure we have entry_time for bar filtering
        if entry_time is None:
            pst = pytz.timezone("US/Pacific")
            entry_time = datetime.now(pst)
            position.entry_time = entry_time

        async with self._get_session() as session:
            # Parallel fetch: quote AND bars (since entry time) simultaneously
            quote_task = self._retry_async(
                self.alpaca_service.get_last_trade_async,
                session,
                position.symbol
            )
            bars_task = self.alpaca_service.fetch_bars(
                session,
                position.symbol,
                start_time=entry_time,
                limit=100  # Enough to cover most trade durations at 1min resolution
            )

            # Wait for both - runs in parallel
            quote_data, bars_data = await asyncio.gather(quote_task, bars_task, return_exceptions=True)

        # Handle quote result
        if isinstance(quote_data, Exception) or not quote_data or "p" not in quote_data:
            self.logger.warning(f"No quote data available for {position.symbol}")
            return

        current_price = float(quote_data["p"])
        position.current_price = current_price
        self.metrics.price_updates += 1

        # Extract high/low from bars SINCE ENTRY (if available)
        bar_high = current_price
        bar_low = current_price

        if not isinstance(bars_data, Exception) and bars_data and len(bars_data) > 0:
            try:
                # Alpaca bar format: {"h": high, "l": low, "o": open, "c": close, "t": timestamp, ...}
                bar_high = max(
                    max((float(bar.get("h", current_price)) for bar in bars_data), default=current_price),
                    current_price
                )
                bar_low = min(
                    min((float(bar.get("l", current_price)) for bar in bars_data), default=current_price),
                    current_price
                )
                # self.logger.info(f"Bars fetched -{len(bars_data)} Bar high: {bar_high}, bar low: {bar_low}")
            except (KeyError, TypeError, ValueError) as e:
                self.logger.debug(f"{position.symbol}: Error parsing bars: {e}")
                bar_high = current_price
                bar_low = current_price

        # Track price extremes - ensure valid starting values (not 0 or None)
        existing_high = getattr(position, "highest_price", None)
        existing_low = getattr(position, "lowest_price", None)

        # Use entry as default if existing values are missing, None, zero, or invalid
        valid_high = existing_high if existing_high and existing_high > 0 else entry
        valid_low = existing_low if existing_low and existing_low > 0 else entry

        # Update extremes using bar highs/lows (since entry time)
        if position.direction == TradeSide.LONG:
            position.highest_price = max(valid_high, bar_high)
            position.lowest_price = min(valid_low, bar_low)
        else:
            position.lowest_price = min(valid_low, bar_low)
            position.highest_price = max(valid_high, bar_high)

        # Track MFE/MAE in R
        rps = self._risk_per_share(position)
        if rps <= 0:
            return

        r_now = self._current_r_multiple(position)

        # MFE: Maximum favorable excursion (best R achieved)
        # For LONG: based on highest_price, For SHORT: based on lowest_price
        if position.direction == TradeSide.LONG:
            favorable_r = (position.highest_price - entry) / rps
        else:
            favorable_r = (entry - position.lowest_price) / rps

        mfe_r = getattr(position, "mfe_r", None)
        if mfe_r is None:
            mfe_r = favorable_r
        mfe_r = max(mfe_r, favorable_r)

        # MAE: Maximum adverse excursion (worst R experienced)
        # For LONG: based on lowest_price, For SHORT: based on highest_price
        if position.direction == TradeSide.LONG:
            adverse_move = (position.lowest_price - entry) / rps
        else:
            adverse_move = (entry - position.highest_price) / rps

        mae_r = getattr(position, "mae_r", None)
        if mae_r is None:
            mae_r = adverse_move
        mae_r = min(mae_r, adverse_move)

        # Peak R for giveback control (tracks current R, not price extremes)
        peak_r = getattr(position, "peak_r", None)
        if peak_r is None:
            peak_r = r_now
        old_peak = peak_r
        peak_r = max(peak_r, r_now)

        position.mfe_r = float(mfe_r)
        position.mae_r = float(mae_r)
        position.peak_r = float(peak_r)

        should_persist_mfe_mae = (
                self.metrics.monitoring_cycles % 10 == 0 or
                abs(mfe_r - (getattr(position, "_last_persisted_mfe_r", 0) or 0)) >= 0.25 or
                abs(mae_r - (getattr(position, "_last_persisted_mae_r", 0) or 0)) >= 0.25
        )

        if should_persist_mfe_mae:
            try:
                await self.position_repo.update_position_mfe_mae(
                    request_id=position.request_id,
                    mfe_r=float(mfe_r),
                    mae_r=float(mae_r),
                    peak_r=float(peak_r),
                )
                setattr(position, "_last_persisted_mfe_r", mfe_r)
                setattr(position, "_last_persisted_mae_r", mae_r)
                self.metrics.database_queries += 1
            except Exception as e:
                self.logger.debug(f"{position.symbol}: Failed to persist MFE/MAE: {e}")

        # Initialize phase if missing
        if not position.phase or position.phase not in [p.value for p in PositionPhase]:
            position.phase = PositionPhase.PROVE.value
            stop_str = f"{position.stop_loss:.2f}" if position.stop_loss is not None else "None"
            self.phase_logger.info(
                f"[INIT] {position.symbol} | Phase=PROVE | Entry=${entry:.2f} | "
                f"Stop={stop_str} | RPS=${rps:.4f} | TF={self._management_timeframe()}"
            )
            try:
                await self.position_repo.update_position_phase(
                    request_id=position.request_id,
                    phase=PositionPhase.PROVE.value,
                    stop_loss=position.stop_loss,
                    mfe_r=position.mfe_r,
                    mae_r=position.mae_r,
                    peak_r=position.peak_r,
                )
            except Exception as e:
                self.logger.debug(f"{position.symbol}: Failed to persist initial phase: {e}")

        # Initialize entry_time if missing
        if getattr(position, "entry_time", None) is None:
            pst = pytz.timezone("US/Pacific")
            setattr(position, "entry_time", datetime.now(pst))

        if self.config["log_all_r_updates"] and peak_r > old_peak:
            self.phase_logger.debug(
                f"[R_UPDATE] {position.symbol} | R={r_now:+.2f} | "
                f"MFE={mfe_r:.2f} | MAE={mae_r:.2f} | Peak={peak_r:.2f} | TF={self._management_timeframe()}"
            )

    # ----------------------------------------------------------------------------------
    # Exit Conditions + State Machine
    # ----------------------------------------------------------------------------------

    async def _check_exit_conditions(self, position: TradePosition):
        if not position.is_active or not hasattr(position, "current_price") or position.current_price <= 0:
            return

        current_price = position.current_price

        if self._should_exit_time():
            await self._execute_exit(position, ExitReason.TIME_EXIT, current_price)
            return

        if position.stop_loss and self._should_exit_stop_loss(position, current_price):
            await self._execute_exit(position, ExitReason.STOP_LOSS, current_price)
            return

        if position.target and self._should_exit_target(position, current_price):
            await self._execute_exit(position, ExitReason.TARGET, current_price)
            return

        await self._apply_position_state_machine(position)

        if position.stop_loss and self._should_exit_stop_loss(position, current_price):
            await self._execute_exit(position, ExitReason.STOP_LOSS, current_price)
            return

    def _pst_now(self) -> datetime:
        pst = pytz.timezone("US/Pacific")
        return datetime.now(pst)

    def _management_timeframe(self) -> str:
        """
        Uses 5min management until 08:00 PST, then 15min.
        This matches your entry system behavior (5m until 8am, then 15m).
        """
        t = self._pst_now().time()
        return "5min" if t < time(8, 0) else "15min"

    def _should_exit_time(self) -> bool:
        exit_time_str = EXIT_ALL_TIME
        if not exit_time_str:
            return False

        try:
            exit_hour, exit_minute = map(int, exit_time_str.split(":"))
            pst = pytz.timezone("US/Pacific")
            current_pst = datetime.now(pst).time()
            exit_t = time(exit_hour, exit_minute)
            return current_pst >= exit_t
        except Exception as e:
            self.logger.error(f"Invalid EXIT_ALL_TIME '{exit_time_str}': {e}")
            return False

    def _should_exit_stop_loss(self, position: TradePosition, current_price: float) -> bool:
        if position.direction == TradeSide.LONG:
            return current_price <= position.stop_loss
        return current_price >= position.stop_loss

    def _should_exit_target(self, position: TradePosition, current_price: float) -> bool:
        if position.direction == TradeSide.LONG:
            return current_price >= position.target
        return current_price <= position.target

    # ----------------------------------------------------------------------------------
    # State Machine Core
    # ----------------------------------------------------------------------------------

    async def _apply_position_state_machine(self, p: TradePosition):
        r_now = self._current_r_multiple(p)
        mfe_r = float(p.mfe_r or r_now)
        mae_r = float(p.mae_r or 0.0)
        peak_r = float(p.peak_r or r_now)

        phase_val = p.phase or PositionPhase.PROVE.value
        try:
            phase = PositionPhase(phase_val)
        except (ValueError, TypeError):
            phase = PositionPhase.PROVE
            p.phase = PositionPhase.PROVE.value

        # PROVE
        if phase == PositionPhase.PROVE:
            stagnation_result = self._check_prove_stagnation(p, r_now)
            if stagnation_result.get("failed"):
                self._log_early_invalidation(p, "stagnation", stagnation_result)
                await self._execute_exit(p, ExitReason.TECHNICAL_EXIT, p.current_price)
                return

            badpath_result = self._check_prove_badpath(p, mfe_r, mae_r)
            if badpath_result.get("failed"):
                self._log_early_invalidation(p, "bad_path", badpath_result)
                await self._execute_exit(p, ExitReason.TECHNICAL_EXIT, p.current_price)
                return

            if r_now >= self.config["protect_at_r"]:
                self._log_phase_transition(
                    p,
                    PositionPhase.PROVE,
                    PositionPhase.PROTECT,
                    trigger_reason=f"r_threshold ({r_now:.2f} >= {self.config['protect_at_r']})",
                    action="phase_advance",
                )
                p.phase = PositionPhase.PROTECT.value
                await self._apply_protect_actions(p, r_now)
                await self._persist_phase_transition(p, PositionPhase.PROTECT)
            return

        # PROTECT
        if phase == PositionPhase.PROTECT:
            await self._apply_protect_actions(p, r_now)

            # Use regime-aware trail threshold
            ov = self._regime_overrides()
            trail_at = float(ov.get("trail_at_r", self.config["trail_at_r"]))

            if r_now >= trail_at:
                self._log_phase_transition(
                    p,
                    PositionPhase.PROTECT,
                    PositionPhase.TRAIL,
                    trigger_reason=f"r_threshold ({r_now:.2f} >= {trail_at})",
                    action="phase_advance",
                )
                p.phase = PositionPhase.TRAIL.value
                await self._apply_trail_actions(p, r_now, peak_r)
                await self._persist_phase_transition(p, PositionPhase.TRAIL)
            return

        # TRAIL
        if phase == PositionPhase.TRAIL:
            await self._apply_trail_actions(p, r_now, peak_r)
            return

    def _get_stagnation_params(self) -> Tuple[int, float]:
        """
        Get stagnation parameters with support for:
        1. Manual override file (highest priority, with expiration)
        2. Time-of-day adaptive defaults (midday is slower)
        3. Config defaults (fallback)

        Override file format (config/stagnation_override.json):
        {
            "prove_stagnation_minutes": 30,
            "prove_min_r_by_timeout": 0.10,
            "override_until": "2026-01-22T16:00:00"  // ISO format, PST
        }
        """
        # 1. Check for manual override file
        override_file = Path("config/stagnation_override.json")
        if override_file.exists():
            try:
                overrides = json.loads(override_file.read_text())
                expire_str = overrides.get("override_until")

                if expire_str:
                    pst = pytz.timezone("US/Pacific")
                    # Parse expiration time
                    expire_time = datetime.fromisoformat(expire_str.replace("Z", "+00:00"))
                    if expire_time.tzinfo is None:
                        expire_time = pst.localize(expire_time)

                    now = datetime.now(pst)

                    if now < expire_time:
                        minutes = overrides.get("prove_stagnation_minutes", self.config["prove_stagnation_minutes"])
                        min_r = overrides.get("prove_min_r_by_timeout", self.config["prove_min_r_by_timeout"])
                        self.logger.debug(f"Using stagnation override: {minutes}min, {min_r}R (expires {expire_str})")
                        return (int(minutes), float(min_r))
                    else:
                        self.logger.debug(f"Stagnation override expired at {expire_str}")
            except Exception as e:
                self.logger.warning(f"Failed to read stagnation override file: {e}")

        # 2. Time-of-day adaptive defaults
        hour = self._pst_now().hour

        if hour < 7:  # Pre-market (before 7am PST): can be volatile
            return (15, 0.20)
        elif hour < 10:  # Morning session (7-10am): active, normal params
            return (
                self.config["prove_stagnation_minutes"],
                self.config["prove_min_r_by_timeout"]
            )
        elif hour < 14:  # Midday (10am-2pm): typically slow, relax params
            return (30, 0.10)
        else:  # Afternoon (2pm+): moderate activity
            return (25, 0.12)

    def _check_prove_stagnation(self, p: TradePosition, r_now: float) -> Dict[str, Any]:
        entry_time = getattr(p, "entry_time", None)
        if not isinstance(entry_time, datetime):
            return {"failed": False}

        pst = pytz.timezone("US/Pacific")
        now = datetime.now(pst)

        if entry_time.tzinfo is None:
            entry_time = pst.localize(entry_time)

        # Get adaptive stagnation parameters
        minutes, min_r = self._get_stagnation_params()

        time_elapsed = (now - entry_time).total_seconds() / 60

        if time_elapsed >= minutes and r_now < min_r:
            return {
                "failed": True,
                "time_elapsed_min": round(time_elapsed, 1),
                "threshold_min": minutes,
                "current_r": round(r_now, 3),
                "required_r": min_r,
            }
        return {"failed": False, "time_elapsed_min": round(time_elapsed, 1)}

    def _check_prove_badpath(self, p: TradePosition, mfe_r: float, mae_r: float) -> Dict[str, Any]:
        badpath_mae = self.config["prove_badpath_mae_r"]
        badpath_mfe = self.config["prove_badpath_mfe_r"]

        # Sanity check: MAE should never be worse than -2R in normal conditions
        # Values like -157R indicate a calculation bug (e.g., uninitialized price extremes)
        if mae_r < -5.0:
            self.logger.warning(
                f"{p.symbol}: Suspicious MAE value {mae_r:.2f}R detected, skipping bad_path check. "
                f"This may indicate uninitialized price tracking."
            )
            return {"failed": False, "skipped": True, "reason": "suspicious_mae"}

        if mae_r <= -abs(badpath_mae) and mfe_r < badpath_mfe:
            return {
                "failed": True,
                "mae_r": round(mae_r, 3),
                "mae_threshold": -abs(badpath_mae),
                "mfe_r": round(mfe_r, 3),
                "mfe_threshold": badpath_mfe,
            }
        return {"failed": False}

    # ----------------------------------------------------------------------------------
    # PROTECT Actions
    # ----------------------------------------------------------------------------------

    async def _apply_protect_actions(self, p: TradePosition, r_now: float):
        rps = self._risk_per_share(p)
        if rps <= 0:
            return

        offset_r = self.config["protect_stop_offset_r"]
        new_stop = self._breakeven_price(p, offset_r=offset_r)
        old_stop = p.stop_loss

        if p.stop_loss is None or self._is_stop_improvement(p, new_stop):
            p.stop_loss = new_stop
            await self._persist_stop(p)
            self._log_stop_update(
                p, old_stop, new_stop,
                reason=f"protect_be (offset={offset_r}R)",
            )

        do_partial = bool(DO_PARTIAL_TP) if "DO_PARTIAL_TP" in globals() else False
        partial_at = float(PARTIAL_AT_R) if "PARTIAL_AT_R" in globals() else self.config["protect_partial_at_r"]
        partial_frac = float(PARTIAL_FRACTION) if "PARTIAL_FRACTION" in globals() else self.config[
            "protect_partial_fraction"]

        if do_partial and (not getattr(p, "partial_taken", False)) and r_now >= partial_at and p.quantity >= 2:
            await self._maybe_take_partial(p, partial_frac)
            p.partial_taken = True

            try:
                await self.position_repo.update_position_partial_flags(
                    request_id=p.request_id,
                    partial_taken=True,
                    new_quantity=p.quantity,
                    new_stop_loss=p.stop_loss,
                )
                self.metrics.database_queries += 1
            except Exception as e:
                self.logger.error(f"{p.symbol}: Failed to persist partial flags: {e}")

    # ----------------------------------------------------------------------------------
    # TRAIL Actions
    # ----------------------------------------------------------------------------------

    async def _apply_trail_actions(self, p: TradePosition, r_now: float, peak_r: float):
        max_giveback = float(self.config["max_giveback_from_peak_r"])
        giveback = peak_r - r_now

        if giveback >= max_giveback:
            lock_r = 0.25
            lock_stop = self._breakeven_price(p, offset_r=lock_r)
            old_stop = p.stop_loss

            if p.stop_loss is None or self._is_stop_improvement(p, lock_stop):
                p.stop_loss = lock_stop
                await self._persist_stop(p)
                self._log_stop_update(
                    p, old_stop, lock_stop,
                    reason=f"giveback_control (gave back {giveback:.2f}R from peak {peak_r:.2f}R)",
                )

        candidates = await self._compute_trailing_candidates(p)
        if not candidates:
            return

        chosen_stop, chosen_method = self._choose_trailing_stop(p, candidates)
        if chosen_stop is None:
            return

        chosen_stop = float(self._round_price(chosen_stop))
        old_stop = p.stop_loss

        if p.stop_loss is None or self._is_stop_improvement(p, chosen_stop):
            p.stop_loss = chosen_stop
            await self._persist_stop(p)
            self._log_stop_update(
                p, old_stop, chosen_stop,
                reason=f"trail_{chosen_method}",
                candidates=candidates,
                chosen_method=chosen_method,
            )

    async def _compute_trailing_candidates(self, p: TradePosition) -> List[Tuple[str, float]]:
        # Respect global DO_TRAIL if present
        if "DO_TRAIL" in globals() and not DO_TRAIL:
            return []

        tf = self._management_timeframe()
        ov = self._regime_overrides()

        limit = int(self.config["trail_candle_limit"])
        try:
            candles, daily_context = await self.candlestick_service.get_combined_bars_with_context(
                p.symbol, timeframe=tf, limit=limit
            )
        except Exception as e:
            self.logger.debug(f"{p.symbol}: could not load candles for trailing (tf={tf}): {e}")
            return []

        if not candles or len(candles) < 3:
            return []

        last = candles[-1]
        prev = candles[-2]

        atr_val = getattr(last, "atr", None)
        ema8_val = getattr(last, "ema8", None)

        def _is_valid_num(x) -> bool:
            try:
                return x is not None and float(x) == float(x)
            except Exception:
                return False

        candidates: List[Tuple[str, float]] = []

        swing_buffer = float(ov.get("swing_atr_buffer", self.config["swing_atr_buffer"]))
        atr_mult = float(ov.get("atr_multiple", self.config["atr_multiple"]))
        ema_buf = float(ov.get("ema_atr_buffer", self.config["ema_atr_buffer"]))

        # Swing candidate
        if self.config["enable_swing_candidate"] and (TRAIL_USE_SWING if "TRAIL_USE_SWING" in globals() else True):
            if _is_valid_num(atr_val):
                low1 = getattr(last, "low", None)
                low2 = getattr(prev, "low", None)
                high1 = getattr(last, "high", None)
                high2 = getattr(prev, "high", None)

                if p.direction == TradeSide.LONG:
                    if _is_valid_num(low1) and _is_valid_num(low2):
                        swing = min(float(low1), float(low2))
                        candidates.append(("swing", swing - swing_buffer * float(atr_val)))
                else:
                    if _is_valid_num(high1) and _is_valid_num(high2):
                        swing = max(float(high1), float(high2))
                        candidates.append(("swing", swing + swing_buffer * float(atr_val)))

        # ATR candidate
        if self.config["enable_atr_candidate"] and (TRAIL_USE_ATR if "TRAIL_USE_ATR" in globals() else True):
            if _is_valid_num(atr_val):
                if p.direction == TradeSide.LONG:
                    candidates.append(("atr", float(last.close) - atr_mult * float(atr_val)))
                else:
                    candidates.append(("atr", float(last.close) + atr_mult * float(atr_val)))

        # EMA8 candidate
        if self.config["enable_ema_clamp"] and (TRAIL_USE_EMA8 if "TRAIL_USE_EMA8" in globals() else True):
            if _is_valid_num(atr_val) and _is_valid_num(ema8_val) and ema_buf > 0:
                if p.direction == TradeSide.LONG:
                    candidates.append(("ema8", float(ema8_val) - ema_buf * float(atr_val)))
                else:
                    candidates.append(("ema8", float(ema8_val) + ema_buf * float(atr_val)))

        return candidates

    def _choose_trailing_stop(self, p: TradePosition, candidates: List[Tuple[str, float]]) -> Tuple[
        Optional[float], Optional[str]]:
        """
        Choose trailing stop based on policy.

        Policies:
        - tightest: Closest to current price (most protective, locks more profit)
        - loosest:  Farthest from current price (gives more room, risks more giveback)
        - swing_only, atr_only, ema8_only: Use specific method only

        For LONG positions:
        - tightest = highest stop value (closer to price)
        - loosest  = lowest stop value (further from price)

        For SHORT positions:
        - tightest = lowest stop value (closer to price)
        - loosest  = highest stop value (further from price)

        Returns: (stop_value, method_name)
        """
        if not candidates:
            return None, None

        policy = str(self.config.get("trail_choose", "tightest")).lower()

        # Optional deterministic policies (single method)
        if policy in ("swing_only", "atr_only", "ema8_only"):
            wanted = policy.replace("_only", "")
            for name, val in candidates:
                if name == wanted:
                    return val, name
            # If not available, fall back to tightest
            policy = "tightest"

        if p.direction == TradeSide.LONG:
            if policy == "tightest":
                # Highest stop = closest to price = most protective
                name, val = max(candidates, key=lambda kv: kv[1])
                return val, name
            elif policy == "loosest":
                # Lowest stop = farthest from price = gives more room
                name, val = min(candidates, key=lambda kv: kv[1])
                return val, name
            # default fallback: prefer swing if present
            for name, val in candidates:
                if name == "swing":
                    return val, name
            name, val = max(candidates, key=lambda kv: kv[1])
            return val, name
        else:
            if policy == "tightest":
                # Lowest stop = closest to price = most protective
                name, val = min(candidates, key=lambda kv: kv[1])
                return val, name
            elif policy == "loosest":
                # Highest stop = farthest from price = gives more room
                name, val = max(candidates, key=lambda kv: kv[1])
                return val, name
            for name, val in candidates:
                if name == "swing":
                    return val, name
            name, val = min(candidates, key=lambda kv: kv[1])
            return val, name

    def _is_stop_improvement(self, p: TradePosition, new_stop: float) -> bool:
        if p.stop_loss is None:
            return True
        if p.direction == TradeSide.LONG:
            return new_stop > p.stop_loss
        return new_stop < p.stop_loss

    async def _persist_stop(self, p: TradePosition):
        try:
            if hasattr(self.position_repo, "update_position_stop_loss"):
                moved_to_be = bool(getattr(p, "moved_to_breakeven", False))
                await self.position_repo.update_position_stop_loss(p.request_id, p.stop_loss, moved_to_be)
                self.metrics.database_queries += 1
        except Exception as e:
            self.logger.error(f"{p.symbol}: failed to persist stop: {e}")

    async def _persist_phase_transition(self, p: TradePosition, new_phase: PositionPhase):
        try:
            await self.position_repo.update_position_phase(
                request_id=p.request_id,
                phase=new_phase.value,
                stop_loss=p.stop_loss,
                mfe_r=p.mfe_r,
                mae_r=p.mae_r,
                peak_r=p.peak_r,
            )
            self.metrics.database_queries += 1
            self.logger.debug(f"{p.symbol}: Persisted phase transition to {new_phase.value}")
        except Exception as e:
            self.logger.error(f"{p.symbol}: Failed to persist phase transition: {e}")

    # ----------------------------------------------------------------------------------
    # Exit Execution
    # ----------------------------------------------------------------------------------

    async def _execute_exit(self, position: TradePosition, reason: ExitReason, exit_price: float):
        phase_val = position.phase or PositionPhase.PROVE.value

        try:
            rounded_exit_price = float(self._round_price(exit_price))

            if position.direction == TradeSide.LONG:
                pnl = (rounded_exit_price - position.entry_price) * position.quantity
            else:
                pnl = (position.entry_price - rounded_exit_price) * position.quantity

            r_now = self._current_r_multiple(position)
            mfe_r = getattr(position, "mfe_r", 0) or 0
            mae_r = getattr(position, "mae_r", 0) or 0

            self.logger.info(
                f"Exiting position {position.symbol}: {reason.value} at ${rounded_exit_price:.2f}, "
                f"P&L: ${pnl:.2f}, R={r_now:+.2f}, TF={self._management_timeframe()}"
            )

            self._log_phase_transition(
                position,
                PositionPhase(phase_val) if phase_val in [p.value for p in PositionPhase] else PositionPhase.PROVE,
                PositionPhase.EXITED,
                trigger_reason=reason.value,
                action="exit",
                extra={
                    "exit_price": rounded_exit_price,
                    "pnl": round(pnl, 2),
                    "final_r": round(r_now, 3),
                    "mfe_r": round(mfe_r, 3),
                    "mae_r": round(mae_r, 3),
                    "efficiency": round(r_now / mfe_r, 2) if mfe_r > 0 else 0,
                    "management_tf": self._management_timeframe(),
                },
            )

            try:
                await self._retry_async(
                    self.order_service.exit,
                    position.symbol,
                    rounded_exit_price,
                    position.quantity,
                    position.use_ghost_url
                )
            except Exception as e:
                self.logger.error(f"Failed to execute exit order for {position.symbol}: {e}")

            success = await self.position_repo.close_position(
                position.request_id,
                rounded_exit_price,
                reason,
                pnl
            )

            if success:
                self.metrics.exit_conditions_triggered += 1
                position.phase = PositionPhase.EXITED.value
                self.logger.info(f"Position {position.symbol} successfully closed in database")
            else:
                self.logger.error(f"Failed to update position {position.symbol} in database")
                raise ExitExecutionError(f"Database update failed for {position.symbol}")

        except Exception as e:
            self.logger.error(f"Failed to execute exit for {position.symbol}: {e}")
            raise ExitExecutionError(f"Exit execution failed: {e}") from e

    # ----------------------------------------------------------------------------------
    # Partial Exits
    # ----------------------------------------------------------------------------------

    async def _maybe_take_partial(self, p: TradePosition, fraction: float) -> None:
        try:
            qty = max(1, int(round(p.quantity * fraction)))
            if qty >= p.quantity:
                qty = p.quantity // 3 or 1
            if qty <= 0:
                return

            exit_px = float(self._round_price(p.current_price))

            if hasattr(self.order_service, "cancel_and_sell"):
                await self._retry_async(self.order_service.cancel_and_sell, p.symbol, exit_px, qty, p.use_ghost_url)
            else:
                await self._retry_async(self.order_service.exit, p.symbol, exit_px, qty, p.use_ghost_url)

            p.quantity -= qty

            be_stop = self._breakeven_price(p, offset_r=self.config["protect_stop_offset_r"])
            old_stop = p.stop_loss
            if p.stop_loss is None or self._is_stop_improvement(p, be_stop):
                p.stop_loss = be_stop

            if hasattr(self.position_repo, "reduce_position_quantity"):
                await self.position_repo.reduce_position_quantity(p.request_id, p.quantity, p.stop_loss, True)
                self.metrics.database_queries += 1

            self._log_partial_taken(p, qty, exit_px, fraction)

        except Exception as e:
            self.logger.error(f"{p.symbol}: partial exit failed: {e}")

    # ----------------------------------------------------------------------------------
    # Risk + R Helpers
    # ----------------------------------------------------------------------------------

    def _risk_per_share(self, p: TradePosition) -> float:
        if getattr(p, "initial_risk_per_share", None) and p.initial_risk_per_share > 0:
            return p.initial_risk_per_share
        if getattr(p, "initial_stop_loss", None) is None:
            return 0.0
        rps = abs(p.entry_price - p.initial_stop_loss)
        p.initial_risk_per_share = rps
        return rps

    def _current_r_multiple(self, p: TradePosition) -> float:
        rps = self._risk_per_share(p)
        if rps <= 0 or getattr(p, "current_price", 0) <= 0:
            return 0.0
        move = (p.current_price - p.entry_price) if p.direction == TradeSide.LONG else (p.entry_price - p.current_price)
        return move / rps

    def _breakeven_price(self, p: TradePosition, offset_r: float = 0.0) -> float:
        rps = self._risk_per_share(p)
        offset = offset_r * rps
        be = p.entry_price + (offset if p.direction == TradeSide.LONG else -offset)
        return float(self._round_price(be))

    # ----------------------------------------------------------------------------------
    # Status / Health / History
    # ----------------------------------------------------------------------------------

    async def _log_status(self):
        try:
            active_positions = await self.get_active_positions()
            active_count = len(active_positions)
        except Exception as e:
            self.logger.error(f"Error getting active positions count for status: {e}")
            active_count = 0

        status_msg = (
            f"Monitor Status - State: {self.state.value}, "
            f"TF={self._management_timeframe()}, "
            f"Active: {active_count}, "
            f"Cycles: {self.metrics.monitoring_cycles}, "
            f"Avg Duration: {self.metrics.average_check_duration:.2f}s, "
            f"Exits: {self.metrics.exit_conditions_triggered}, "
            f"Phase Transitions: {self.metrics.phase_transitions} "
            f"(PROVE→PROTECT: {self.metrics.prove_to_protect}, "
            f"PROTECT→TRAIL: {self.metrics.protect_to_trail}, "
            f"Early Kills: {self.metrics.early_invalidations}), "
            f"Partials: {self.metrics.partials_taken}, "
            f"Stop Updates: {self.metrics.stop_updates}"
        )
        self.logger.info(status_msg)

    def get_status(self) -> Dict[str, Any]:
        return {
            "state": self.state.value,
            "metrics": {
                "monitoring_cycles": self.metrics.monitoring_cycles,
                "positions_checked": self.metrics.positions_checked,
                "price_updates": self.metrics.price_updates,
                "exit_conditions_triggered": self.metrics.exit_conditions_triggered,
                "errors": self.metrics.errors,
                "database_queries": self.metrics.database_queries,
                "last_check_time": self.metrics.last_check_time.isoformat() if self.metrics.last_check_time else None,
                "average_check_duration": self.metrics.average_check_duration,
                "phase_transitions": self.metrics.phase_transitions,
                "prove_to_protect": self.metrics.prove_to_protect,
                "protect_to_trail": self.metrics.protect_to_trail,
                "early_invalidations": self.metrics.early_invalidations,
                "partials_taken": self.metrics.partials_taken,
                "stop_updates": self.metrics.stop_updates,
            },
            "circuit_breaker": {
                "is_open": self._is_circuit_breaker_open(),
                "failure_count": self._circuit_breaker_count,
                "reset_time": self._circuit_breaker_reset_time.isoformat() if self._circuit_breaker_reset_time else None,
            },
            "state_machine": {
                "protect_at_r": self.config["protect_at_r"],
                "trail_at_r": self.config["trail_at_r"],
                "prove_stagnation_minutes": self.config["prove_stagnation_minutes"],
                "max_giveback_from_peak_r": self.config["max_giveback_from_peak_r"],
                "current_stagnation_params": {
                    "minutes": self._get_stagnation_params()[0],
                    "min_r": self._get_stagnation_params()[1],
                },
            },
            "management": {
                "current_tf": self._management_timeframe(),
                "regime_overrides": self._regime_overrides(),
            }
        }

    async def get_status_with_db_stats(self) -> Dict[str, Any]:
        status = self.get_status()

        try:
            phase_stats = await self.position_repo.get_phase_statistics()
            status["phase_statistics"] = phase_stats
        except Exception as e:
            self.logger.error(f"Failed to get phase statistics: {e}")
            status["phase_statistics"] = {"error": str(e)}

        return status

    def set_stagnation_override(
            self,
            minutes: int,
            min_r: float,
            duration_hours: float = 4.0
    ) -> Dict[str, Any]:
        """
        Set a temporary stagnation override that auto-expires.

        Args:
            minutes: Stagnation timeout in minutes
            min_r: Minimum R required by timeout
            duration_hours: How long the override lasts (default 4 hours)

        Returns:
            Dict with override details

        Example:
            monitor.set_stagnation_override(30, 0.10, duration_hours=2)
        """
        pst = pytz.timezone("US/Pacific")
        now = datetime.now(pst)
        expire_time = now + timedelta(hours=duration_hours)

        override_data = {
            "prove_stagnation_minutes": minutes,
            "prove_min_r_by_timeout": min_r,
            "override_until": expire_time.isoformat(),
            "set_at": now.isoformat(),
            "reason": "manual_override"
        }

        override_file = Path("config/stagnation_override.json")
        override_file.parent.mkdir(parents=True, exist_ok=True)
        override_file.write_text(json.dumps(override_data, indent=2))

        self.logger.info(
            f"Stagnation override set: {minutes}min, {min_r}R until {expire_time.strftime('%H:%M PST')}"
        )

        return override_data

    def clear_stagnation_override(self) -> bool:
        """Remove any active stagnation override."""
        override_file = Path("config/stagnation_override.json")
        if override_file.exists():
            override_file.unlink()
            self.logger.info("Stagnation override cleared")
            return True
        return False

    def get_phase_history(self, symbol: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
        history = self._phase_history
        if symbol:
            history = [e for e in history if e.symbol == symbol]
        return [e.to_log_dict() for e in history[-limit:]]

    def get_phase_summary(self) -> Dict[str, Any]:
        if not self._phase_history:
            return {"total_events": 0}

        transitions_by_type = {}
        exits_by_reason = {}
        avg_time_to_protect = []
        avg_time_to_trail = []

        for event in self._phase_history:
            key = f"{event.from_phase} → {event.to_phase}"
            transitions_by_type[key] = transitions_by_type.get(key, 0) + 1

            if event.to_phase == "exited":
                exits_by_reason[event.trigger_reason] = exits_by_reason.get(event.trigger_reason, 0) + 1

            if event.to_phase == "protect" and event.from_phase == "prove":
                avg_time_to_protect.append(event.time_in_trade_minutes)
            elif event.to_phase == "trail" and event.from_phase == "protect":
                avg_time_to_trail.append(event.time_in_trade_minutes)

        return {
            "total_events": len(self._phase_history),
            "transitions_by_type": transitions_by_type,
            "exits_by_reason": exits_by_reason,
            "avg_time_to_protect_min": round(sum(avg_time_to_protect) / len(avg_time_to_protect),
                                             1) if avg_time_to_protect else None,
            "avg_time_to_trail_min": round(sum(avg_time_to_trail) / len(avg_time_to_trail),
                                           1) if avg_time_to_trail else None,
        }

    async def force_position_check(self, symbol: Optional[str] = None) -> Dict[str, Any]:
        try:
            positions = await self.get_active_positions()
            if symbol:
                positions = [p for p in positions if p.symbol == symbol]

            if not positions:
                return {"checked": 0, "message": "No positions found"}

            results = []
            for p in positions:
                try:
                    await self._check_single_position(p)
                    results.append({
                        "symbol": p.symbol,
                        "status": "checked",
                        "phase": getattr(p, "phase", None),
                        "current_r": round(self._current_r_multiple(p), 3),
                        "mfe_r": round(getattr(p, "mfe_r", 0) or 0, 3),
                        "mae_r": round(getattr(p, "mae_r", 0) or 0, 3),
                        "tf": self._management_timeframe(),
                    })
                except Exception as e:
                    results.append({"symbol": p.symbol, "status": "error", "error": str(e)})

            return {"checked": len(results), "results": results, "timestamp": datetime.now().isoformat()}
        except Exception as e:
            self.logger.error(f"Failed to force position check: {e}")
            raise TradeMonitorError(f"Failed to force check: {e}") from e

    async def health_check(self) -> Dict[str, Any]:
        health_status = {"status": "healthy", "timestamp": datetime.now().isoformat(), "components": {}}

        try:
            try:
                positions = await self.get_active_positions()
                health_status["components"]["database_connectivity"] = {
                    "status": "healthy",
                    "active_positions_count": len(positions),
                }
            except Exception as e:
                health_status["components"]["database_connectivity"] = {"status": "unhealthy", "error": str(e)}

            db_health = await self.position_repo.health_check()
            health_status["components"]["database"] = db_health

            health_status["components"]["monitor"] = {
                "state": self.state.value,
                "is_running": self.state == MonitoringState.RUNNING,
                "circuit_breaker_open": self._is_circuit_breaker_open(),
            }

            health_status["components"]["session"] = {
                "is_open": self._session is not None and not self._session.closed if self._session else False
            }

            component_statuses = [c.get("status", "unknown") for c in health_status["components"].values()]
            if "unhealthy" in component_statuses:
                health_status["status"] = "unhealthy"
            elif self.state == MonitoringState.ERROR or self._is_circuit_breaker_open():
                health_status["status"] = "degraded"
            elif self.state != MonitoringState.RUNNING:
                health_status["status"] = "stopped"

        except Exception as e:
            health_status["status"] = "unhealthy"
            health_status["error"] = str(e)

        return health_status

    async def get_position_by_symbol(self, symbol: str) -> List[TradePosition]:
        try:
            positions = await self.position_repo.get_active_positions(symbol)
            self.metrics.database_queries += 1
            return positions
        except Exception as e:
            self.logger.error(f"Failed to get positions for {symbol}: {e}")
            raise TradeMonitorError(f"Failed to get positions for {symbol}: {e}") from e

    async def __aenter__(self):
        await self.start_monitoring()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.stop_monitoring()

    def __repr__(self) -> str:
        return f"TradeMonitor(state={self.state.value}, phases_logged={self.metrics.phase_transitions})"