from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime
from typing import Optional
import uuid

from services.candle_models import Candle


class TradeDirection(Enum):
    LONG = "LONG"
    SHORT = "SHORT"

class ExitReason(Enum):
    STOP_LOSS = "STOP_HIT"
    TARGET = "TARGET_HIT"
    TRAILING_STOP = "TRAILING_STOP"
    TECHNICAL_EXIT = "TECHNICAL_EXIT"
    TIME_EXIT = "TIME_EXIT"
    MANUAL_EXIT = "MANUAL_EXIT"
@dataclass
class TradePosition:
    id: int
    symbol: str
    entry_price: float
    quantity: int
    direction: TradeDirection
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
    report_bag: dict = field(default_factory=dict)
    current_price: float = 0.0
    highest_price: float = 0.0
    lowest_price : float = 0.0



