"""
Pending Setup Tracker
=====================

Tracks pending (wait) setups that haven't triggered yet.
Handles expiration, invalidation, and trigger detection.

A "pending setup" is created when your analyzer says:
  "Wait for long at 49" or "Wait for short at 151"

The tracker monitors subsequent bars to detect:
  - TRIGGERED: Price reaches the trigger level
  - EXPIRED: Too many bars passed without triggering
  - INVALIDATED: Market structure changed (price moved too far against)
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Dict, Any
from datetime import datetime
import uuid


class PendingSetupState(Enum):
    """State of a pending setup"""
    ACTIVE = "active"  # Waiting for trigger
    TRIGGERED = "triggered"  # Price hit trigger level
    EXPIRED = "expired"  # Too many bars passed
    INVALIDATED = "invalidated"  # Structure changed / price moved against
    CANCELLED = "cancelled"  # Manually cancelled


@dataclass
class PendingSetup:
    """
    Represents a pending (wait) setup.

    Created when analyzer returns wait_long or wait_short.
    Tracked until triggered, expired, or invalidated.
    """
    setup_id: str
    setup_type: str  # e.g., "ib_breakout", "pullback", "reversal"
    direction: str  # "long" or "short"
    trigger_price: float  # Price that triggers entry
    stop_price: float  # Initial stop price
    target_price: float  # Optional target price
    long_targets: List[float]  # Optional second target price
    created_bar_idx: int  # Bar index when created
    setup_quality: float  # Quality score from analyzer
    reason: str  # Why this setup was identified
    setup_quality : float
    # State tracking
    state: PendingSetupState = PendingSetupState.ACTIVE
    triggered_bar_idx: Optional[int] = None
    triggered_price: Optional[float] = None
    invalidation_reason: Optional[str] = None

    # Configuration
    max_bars_valid: int = 5  # Expires after this many bars

    # Metadata
    created_at: datetime = field(default_factory=datetime.now)

    def is_active(self) -> bool:
        return self.state == PendingSetupState.ACTIVE

    def bars_elapsed(self, current_bar_idx: int) -> int:
        return current_bar_idx - self.created_bar_idx

    def bars_remaining(self, current_bar_idx: int) -> int:
        return max(0, self.max_bars_valid - self.bars_elapsed(current_bar_idx))

    def is_expired(self, current_bar_idx: int) -> bool:
        return self.bars_elapsed(current_bar_idx) >= self.max_bars_valid

    def check_trigger(self, current_high: float, current_low: float, current_close: float) -> bool:
        """
        Check if current bar triggers this setup.

        For long: triggered if price trades at or above trigger_price
        For short: triggered if price trades at or below trigger_price
        """
        if not self.is_active():
            return False

        if self.direction == "long":
            return current_close >= self.trigger_price #avoid fake triggers
            # return current_high >= self.trigger_price
        else:  # short
            return current_close <= self.trigger_price
            # return current_low <= self.trigger_price

    def check_invalidation(self, current_bar, atr: float = None) -> Optional[str]:
        """
        Check if setup should be invalidated.

        Invalidation conditions:
        - Long setup: Price closes below stop
        - Short setup: Price closes above stop
        - Price moved too far against (optional ATR-based)
        """
        if not self.is_active():
            return None

        if self.direction == "long":
            if current_bar.close < self.stop_price:
                return f"Price closed below stop ({current_bar.close:.2f} < {self.stop_price:.2f})"
            # Optional: invalidate if price dropped too far from trigger
            if atr and (self.trigger_price - current_bar.close) > 2 * atr:
                return f"Price dropped >2 ATR below trigger"
        else:  # short
            if current_bar.close > self.stop_price:
                return f"Price closed above stop ({current_bar.close:.2f} > {self.stop_price:.2f})"
            if atr and (current_bar.close - self.trigger_price) > 2 * atr:
                return f"Price rose >2 ATR above trigger"

        return None

    def mark_triggered(self, bar_idx: int, price: float):
        """Mark setup as triggered"""
        self.state = PendingSetupState.TRIGGERED
        self.triggered_bar_idx = bar_idx
        self.triggered_price = price

    def mark_expired(self):
        """Mark setup as expired"""
        self.state = PendingSetupState.EXPIRED

    def mark_invalidated(self, reason: str):
        """Mark setup as invalidated"""
        self.state = PendingSetupState.INVALIDATED
        self.invalidation_reason = reason

    def mark_cancelled(self):
        """Mark setup as cancelled"""
        self.state = PendingSetupState.CANCELLED

    def to_dict(self) -> Dict:
        """Convert to dictionary for serialization"""
        return {
            'setup_id': self.setup_id,
            'setup_type': self.setup_type,
            'direction': self.direction,
            'trigger_price': self.trigger_price,
            'stop_price': self.stop_price,
            'created_bar_idx': self.created_bar_idx,
            'setup_quality': self.setup_quality,
            'reason': self.reason,
            'state': self.state.value,
            'triggered_bar_idx': self.triggered_bar_idx,
            'triggered_price': self.triggered_price,
            'invalidation_reason': self.invalidation_reason,
            'max_bars_valid': self.max_bars_valid,
            'created_at': self.created_at.isoformat()
        }

    @classmethod
    def from_dict(cls, data: Dict) -> 'PendingSetup':
        """Create from dictionary"""
        setup = cls(
            setup_id=data['setup_id'],
            setup_type=data['setup_type'],
            direction=data['direction'],
            trigger_price=data['trigger_price'],
            stop_price=data['stop_price'],
            created_bar_idx=data['created_bar_idx'],
            setup_quality=data['setup_quality'],
            reason=data['reason'],
            max_bars_valid=data.get('max_bars_valid', 5)
        )
        setup.state = PendingSetupState(data['state'])
        setup.triggered_bar_idx = data.get('triggered_bar_idx')
        setup.triggered_price = data.get('triggered_price')
        setup.invalidation_reason = data.get('invalidation_reason')
        if 'created_at' in data:
            setup.created_at = datetime.fromisoformat(data['created_at'])
        return setup

    def __repr__(self):
        return (f"PendingSetup({self.direction} {self.setup_type} @ {self.trigger_price:.2f}, "
                f"state={self.state.value}, quality={self.setup_quality:.1f})")


@dataclass
class TriggerResult:
    """Result when a pending setup is triggered"""
    setup: PendingSetup
    trigger_bar_idx: int
    trigger_price: float
    reason: str

    def to_dict(self) -> Dict:
        return {
            'setup': self.setup.to_dict(),
            'trigger_bar_idx': self.trigger_bar_idx,
            'trigger_price': self.trigger_price,
            'reason': self.reason
        }


class PendingSetupTracker:
    """
    Tracks multiple pending setups with automatic expiration and trigger detection.

    Usage:
        tracker = PendingSetupTracker(max_bars_valid=5, max_pending=3)

        # When analyzer says "wait for long at 49"
        tracker.add_pending_setup(
            setup_type="ib_breakout",
            direction="long",
            trigger_price=49.0,
            stop_price=48.50,
            bar_idx=10,
            setup_quality=7.5,
            reason="IB high breakout setup"
        )

        # On each new bar
        triggers = tracker.process_bar(current_bar, current_bar_idx, atr)
        for trigger in triggers:
            # Execute the trade!
            print(f"TRIGGERED: {trigger.setup.direction} at {trigger.trigger_price}")
    """

    def __init__(
            self,
            max_bars_valid: int = 5,
            max_pending: int = 3,
            allow_opposing: bool = False
    ):
        """
        Args:
            max_bars_valid: Default bars until expiration
            max_pending: Maximum concurrent pending setups
            allow_opposing: Allow both long and short setups simultaneously
        """
        self.max_bars_valid = max_bars_valid
        self.max_pending = max_pending
        self.allow_opposing = allow_opposing

        self._pending: List[PendingSetup] = []
        self._history: List[PendingSetup] = []  # Triggered/expired/invalidated

    def add_pending_setup(
            self,
            setup_type: str,
            direction: str,
            trigger_price: float,
            stop_price: float,
            target_price: float ,
            long_targets: List[float],
            bar_idx: int,
            setup_quality: float = 5.0,
            reason: str = "",
            max_bars_valid: int = None
    ) -> Optional[PendingSetup]:
        """
        Add a new pending setup.

        Returns the setup if added, None if rejected (e.g., at capacity).
        """
        # Validate direction
        direction = direction.lower()
        if direction not in ("long", "short"):
            raise ValueError(f"Invalid direction: {direction}")

        # Check capacity
        active_count = len([s for s in self._pending if s.is_active()])
        if active_count >= self.max_pending:
            # Remove oldest if at capacity
            self._expire_oldest()

        # If not allowing opposing, cancel opposite direction setups
        if not self.allow_opposing:
            opposite = "short" if direction == "long" else "long"
            for setup in self._pending:
                if setup.is_active() and setup.direction == opposite:
                    setup.mark_cancelled()
                    self._history.append(setup)
            self._pending = [s for s in self._pending if s.is_active()]

        # Check for duplicate (same direction, similar trigger price)
        for existing in self._pending:
            if (existing.is_active() and
                    existing.direction == direction and
                    abs(existing.trigger_price - trigger_price) < 0.01):
                # Update existing instead of creating new
                existing.setup_quality = max(existing.setup_quality, setup_quality)
                existing.reason = reason or existing.reason
                return existing

        # Create new setup
        setup = PendingSetup(
            setup_id=str(uuid.uuid4())[:8],
            setup_type=setup_type,
            direction=direction,
            trigger_price=trigger_price,
            stop_price=stop_price,
            target_price=target_price,
            long_targets=long_targets,
            created_bar_idx=bar_idx,
            setup_quality=setup_quality,
            reason=reason,
            max_bars_valid=max_bars_valid or self.max_bars_valid
        )

        self._pending.append(setup)
        return setup

    def process_bar(
            self,
            current_bar,
            current_bar_idx: int,
            atr: float = None
    ) -> List[TriggerResult]:
        """
        Process a new bar, checking for triggers and expirations.

        Args:
            current_bar: Bar object with high, low, close attributes
            current_bar_idx: Current bar index
            atr: Optional ATR for invalidation checks

        Returns:
            List of TriggerResult for any setups that triggered
        """
        triggers = []
        still_pending = []

        for setup in self._pending:
            if not setup.is_active():
                self._history.append(setup)
                continue

            # Check expiration first
            if setup.is_expired(current_bar_idx):
                setup.mark_expired()
                self._history.append(setup)
                continue

            # Check invalidation
            invalidation = setup.check_invalidation(current_bar, atr)
            if invalidation:
                setup.mark_invalidated(invalidation)
                self._history.append(setup)
                continue

            # Check trigger
            if setup.check_trigger(current_bar.high, current_bar.low, current_bar.close):
                # Determine actual trigger price
                if setup.direction == "long":
                    trigger_price = max(setup.trigger_price, current_bar.open)
                else:
                    trigger_price = min(setup.trigger_price, current_bar.open)

                setup.mark_triggered(current_bar_idx, trigger_price)

                triggers.append(TriggerResult(
                    setup=setup,
                    trigger_bar_idx=current_bar_idx,
                    trigger_price=trigger_price,
                    reason=f"{setup.setup_type} {setup.direction} triggered after "
                           f"{setup.bars_elapsed(current_bar_idx)} bars"
                ))
                self._history.append(setup)
                continue

            # Still active
            still_pending.append(setup)

        self._pending = still_pending
        return triggers

    def get_active_setups(self, direction: str = None) -> List[PendingSetup]:
        """Get all active pending setups, optionally filtered by direction"""
        setups = [s for s in self._pending if s.is_active()]
        if direction:
            setups = [s for s in setups if s.direction == direction.lower()]
        return setups

    def has_pending(self, direction: str = None) -> bool:
        """Check if there are any active pending setups"""
        return len(self.get_active_setups(direction)) > 0

    def get_best_setup(self, direction: str = None) -> Optional[PendingSetup]:
        """Get the highest quality active setup"""
        setups = self.get_active_setups(direction)
        if not setups:
            return None
        return max(setups, key=lambda s: s.setup_quality)

    def cancel_all(self, direction: str = None):
        """Cancel all active setups"""
        for setup in self._pending:
            if setup.is_active():
                if direction is None or setup.direction == direction.lower():
                    setup.mark_cancelled()
                    self._history.append(setup)

        if direction:
            self._pending = [s for s in self._pending
                             if s.is_active() or s.direction != direction.lower()]
        else:
            self._pending = []

    def clear_all(self):
        """Clear all setups (active and history)"""
        self._pending = []
        self._history = []

    def get_history(self, limit: int = 20) -> List[PendingSetup]:
        """Get recent history of non-active setups"""
        return self._history[-limit:]

    def get_stats(self) -> Dict:
        """Get statistics about pending setups"""
        active = [s for s in self._pending if s.is_active()]

        triggered = [s for s in self._history if s.state == PendingSetupState.TRIGGERED]
        expired = [s for s in self._history if s.state == PendingSetupState.EXPIRED]
        invalidated = [s for s in self._history if s.state == PendingSetupState.INVALIDATED]

        return {
            'active_count': len(active),
            'active_long': len([s for s in active if s.direction == 'long']),
            'active_short': len([s for s in active if s.direction == 'short']),
            'triggered_count': len(triggered),
            'expired_count': len(expired),
            'invalidated_count': len(invalidated),
            'trigger_rate': len(triggered) / max(1, len(self._history))
        }

    def _expire_oldest(self):
        """Expire the oldest active setup to make room"""
        active = [s for s in self._pending if s.is_active()]
        if active:
            oldest = min(active, key=lambda s: s.created_bar_idx)
            oldest.mark_expired()
            self._history.append(oldest)
            self._pending.remove(oldest)

    def write_to(self, notes: List[str], prefix: str = ""):
        """Write state to log notes"""
        active = self.get_active_setups()
        notes.append(f"{prefix}PendingSetups: {len(active)} active")
        for setup in active:
            notes.append(f"{prefix}  - {setup}")

    def to_dict(self) -> Dict:
        """Serialize tracker state"""
        return {
            'pending': [s.to_dict() for s in self._pending],
            'history': [s.to_dict() for s in self._history[-50:]],  # Keep last 50
            'config': {
                'max_bars_valid': self.max_bars_valid,
                'max_pending': self.max_pending,
                'allow_opposing': self.allow_opposing
            }
        }

    @classmethod
    def from_dict(cls, data: Dict) -> 'PendingSetupTracker':
        """Deserialize tracker state"""
        config = data.get('config', {})
        tracker = cls(
            max_bars_valid=config.get('max_bars_valid', 5),
            max_pending=config.get('max_pending', 3),
            allow_opposing=config.get('allow_opposing', False)
        )
        tracker._pending = [PendingSetup.from_dict(s) for s in data.get('pending', [])]
        tracker._history = [PendingSetup.from_dict(s) for s in data.get('history', [])]
        return tracker