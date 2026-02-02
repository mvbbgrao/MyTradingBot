from dataclasses import dataclass, field
from enum import Enum, auto
from datetime import datetime
from typing import Optional
import uuid

from services.candle_models import Candle


class TradeSide(Enum):
    LONG = "LONG"
    SHORT = "SHORT"


class VolumeBucket(Enum):
    VERY_LOW = "VERY_LOW"  # Holiday / dead tape
    LOW = "LOW"  # Choppy, mean reversion
    MEDIUM = "MEDIUM"  # Healthy participation
    HIGH = "HIGH"  # Strong trend day
    VERY_HIGH = "VERY_HIGH"  # Exhaustion / panic / FOMO


class IntradayBias(Enum):
    """VWAP-based intraday bias - captures real-time momentum."""
    BULLISH = auto()
    BEARISH = auto()
    NEUTRAL = auto()
    UNKNOWN = auto()


class MarketRegimeState(Enum):
    """Intraday EMA39 regime state machine."""
    BULL = auto()
    BULL_TRANSITION = auto()
    BEAR = auto()
    BEAR_TRANSITION = auto()
    RANGE = auto()
    UNKNOWN = auto()


class ExitReason(Enum):
    STOP_LOSS = "STOP_HIT"
    TARGET = "TARGET_HIT"
    TRAILING_STOP = "TRAILING_STOP"
    TECHNICAL_EXIT = "TECHNICAL_EXIT"
    TIME_EXIT = "TIME_EXIT"
    MANUAL_EXIT = "MANUAL_EXIT"


class PositionPhase(Enum):
    """
    3-phase R state machine for position management:

    PROVE:   Early phase - trade must prove quickly; apply early invalidation
    PROTECT: Once trade reaches modest R, reduce risk (profit lock / BE) + optional partial
    TRAIL:   Once trade reaches higher R, trail using structure-first swing + buffers
    EXITED:  Position has been closed
    """
    PROVE = "prove"
    PROTECT = "protect"
    TRAIL = "trail"
    EXITED = "exited"


@dataclass
class TradePosition:
    id: int
    symbol: str
    entry_price: float
    quantity: int
    direction: TradeSide
    entry_time: datetime
    request_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    stop_loss: Optional[float] = None
    target: Optional[float] = None
    is_active: bool = True
    exit_price: Optional[float] = None
    exit_time: Optional[datetime] = None
    exit_reason: Optional[ExitReason] = None
    pnl: float = 0.0
    initial_stop_loss: Optional[float] = None
    use_ghost_url: Optional[bool] = False
    report_bag: dict = field(default_factory=dict)
    current_price: float = 0.0
    highest_price: float = 0.0
    lowest_price: float = 0.0

    # R-aware exit tracking
    initial_risk_per_share: Optional[float] = None  # computed as |entry - initial_stop_loss|
    initial_risk_amount: Optional[float] = None  # risk_per_share * quantity

    # Execution state flags (existing)
    partial_taken_r1_2: bool = False
    moved_to_breakeven: bool = False
    last_trail_update_ts: Optional[datetime] = None

    actual_stop_loss: Optional[float] = None
    initial_quantity: float = 0.0

    # ========================================
    # NEW: State machine phase tracking fields
    # ========================================

    # Current phase in the state machine (PROVE -> PROTECT -> TRAIL -> EXITED)
    phase: str = field(default="prove")  # Store as string for DB compatibility

    # MFE/MAE tracking in R-multiples (persisted for analysis)
    mfe_r: Optional[float] = None  # Maximum Favorable Excursion in R
    mae_r: Optional[float] = None  # Maximum Adverse Excursion in R
    peak_r: Optional[float] = None  # Highest R achieved (for giveback control)

    # Additional partial tracking for multi-tier exits
    partial_taken: bool = False  # Generic partial flag for state machine
    locked_2r: bool = False  # Locked profit at 2R tier
    locked_3r: bool = False  # Locked profit at 3R tier

    def get_phase(self) -> PositionPhase:
        """Get phase as enum."""
        try:
            return PositionPhase(self.phase)
        except (ValueError, TypeError):
            return PositionPhase.PROVE

    def set_phase(self, phase: PositionPhase) -> None:
        """Set phase from enum."""
        self.phase = phase.value