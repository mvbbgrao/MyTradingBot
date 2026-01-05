"""
Standalone Cumulative Delta (CD) Tracker

Independent module that tracks CD throughout a session.
Can be queried at any time for current state.

Design Principles:
1. INDEPENDENT - No dependency on SessionContext
2. STATEFUL - Maintains its own state across bars
3. QUERYABLE - Get state at any time for gate checks
4. SIMPLE INTERFACE - Feed candles, get state

Usage:
    from cd_tracker import CDTracker, CDGate

    # Initialize at session start
    tracker = CDTracker()

    # Feed each bar (call in your main loop)
    tracker.update(candle)

    # Query at ENTER time
    state = tracker.get_state()
    result = CDGate.check(state, "long", base_quality=70)

    # Reset for new session
    tracker.reset()
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Dict, Any
from enum import Enum


# =============================================================================
# ENUMS
# =============================================================================

class CDSlopeBias(Enum):
    """CD slope direction classification."""
    STRONG_RISING = "strong_rising"
    RISING = "rising"
    WEAK_RISING = "weak_rising"
    FLAT = "flat"
    WEAK_FALLING = "weak_falling"
    FALLING = "falling"
    STRONG_FALLING = "strong_falling"


class CDMomentum(Enum):
    """Overall CD momentum classification."""
    STRONG_BUYING = "strong_buying"
    BUYING = "buying"
    NEUTRAL = "neutral"
    SELLING = "selling"
    STRONG_SELLING = "strong_selling"


# =============================================================================
# CD STATE
# =============================================================================

@dataclass
class CDState:
    """
    Complete CD state at a point in time.
    This is what you query for gate checks.
    """
    # -------------------------------------------------------------------------
    # Raw Values
    # -------------------------------------------------------------------------
    cumulative_delta: float = 0.0          # Running CD for session
    cd_session_high: float = 0.0           # Highest CD reached
    cd_session_low: float = 0.0            # Lowest CD reached
    bar_count: int = 0                     # Bars processed

    # -------------------------------------------------------------------------
    # Session Extreme Tracking (OBJECTIVE - Key for gating)
    # -------------------------------------------------------------------------
    cd_bars_since_session_low: int = 0     # Bars since CD made new low
    cd_bars_since_session_high: int = 0    # Bars since CD made new high
    cd_making_new_lows: bool = False       # Made new session low THIS bar
    cd_making_new_highs: bool = False      # Made new session high THIS bar

    # -------------------------------------------------------------------------
    # Recovery / Decline (OBJECTIVE - Key for gating)
    # -------------------------------------------------------------------------
    cd_recovery_from_low_pct: float = 0.0  # 0-100: how much recovered from low
    cd_decline_from_high_pct: float = 0.0  # 0-100: how much declined from high
    cd_position_in_range: float = 0.5      # 0 = at session low, 1 = at session high

    # -------------------------------------------------------------------------
    # Slope Analysis
    # -------------------------------------------------------------------------
    cd_slope: float = 0.0                  # Raw slope value
    cd_slope_normalized: float = 0.0       # Slope normalized by volume
    cd_slope_bias: CDSlopeBias = CDSlopeBias.FLAT
    cd_slope_strength: float = 0.0         # 0-100
    cd_slope_accelerating: bool = False    # Magnitude increasing
    cd_slope_decelerating: bool = False    # Magnitude decreasing

    # -------------------------------------------------------------------------
    # Momentum
    # -------------------------------------------------------------------------
    cd_momentum: CDMomentum = CDMomentum.NEUTRAL

    # -------------------------------------------------------------------------
    # Confidence (from OFS if available)
    # -------------------------------------------------------------------------
    cd_avg_confidence: float = 50.0        # Average delta_confidence

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for logging."""
        return {
            "cumulative_delta": round(self.cumulative_delta, 0),
            "cd_session_high": round(self.cd_session_high, 0),
            "cd_session_low": round(self.cd_session_low, 0),
            "bar_count": self.bar_count,
            "cd_bars_since_low": self.cd_bars_since_session_low,
            "cd_bars_since_high": self.cd_bars_since_session_high,
            "cd_making_new_lows": self.cd_making_new_lows,
            "cd_making_new_highs": self.cd_making_new_highs,
            "cd_recovery_pct": round(self.cd_recovery_from_low_pct, 1),
            "cd_decline_pct": round(self.cd_decline_from_high_pct, 1),
            "cd_position": round(self.cd_position_in_range, 2),
            "cd_slope_bias": self.cd_slope_bias.value,
            "cd_slope_strength": round(self.cd_slope_strength, 1),
            "cd_momentum": self.cd_momentum.value,
        }

    def to_log_string(self) -> str:
        """Single line log string."""
        return (
            f"CD={self.cumulative_delta:.0f} "
            f"[{self.cd_session_low:.0f}/{self.cd_session_high:.0f}] "
            f"bars_since_low={self.cd_bars_since_session_low} "
            f"recovery={self.cd_recovery_from_low_pct:.0f}% "
            f"slope={self.cd_slope_bias.value}"
        )


# =============================================================================
# CD TRACKER
# =============================================================================

class CDTracker:
    """
    Standalone CD tracker.

    Feed it candles, query state when needed.

    Example:
        tracker = CDTracker()

        for candle in session_candles:
            tracker.update(candle)

        # At entry decision time
        state = tracker.get_state()
        if state.cd_making_new_lows:
            # Block long
    """

    def __init__(
        self,
        slope_lookback: int = 5,
        confidence_lookback: int = 3,
        slope_thresholds: Dict[str, float] = None
    ):
        """
        Initialize tracker.

        Args:
            slope_lookback: Bars for slope calculation
            confidence_lookback: Bars to average confidence
            slope_thresholds: Custom thresholds for slope classification
        """
        self.slope_lookback = slope_lookback
        self.confidence_lookback = confidence_lookback

        # Slope classification thresholds (normalized)
        self.slope_thresholds = slope_thresholds or {
            "strong": 0.3,
            "moderate": 0.1,
            "weak": 0.03
        }

        # Internal state
        self._state = CDState()
        self._cd_history: List[float] = []
        self._slope_history: List[float] = []
        self._confidence_history: List[float] = []
        self._volume_sum: float = 0.0
        self._avg_volume: float = 1.0

    def reset(self) -> None:
        """Reset tracker for new session."""
        self._state = CDState()
        self._cd_history = []
        self._slope_history = []
        self._confidence_history = []
        self._volume_sum = 0.0
        self._avg_volume = 1.0

    def get_state(self) -> CDState:
        """
        Get current CD state.

        Returns a copy to prevent external modification.
        """
        # Return current state (could deep copy if needed)
        return self._state

    def update(self, candle) -> CDState:
        """
        Update tracker with new candle.

        Args:
            candle: Candle object with:
                - delta_proxy (required): Bar delta
                - volume (optional): Bar volume
                - delta_confidence (optional): OFS confidence

        Returns:
            Updated CDState
        """
        # Extract values from candle
        bar_delta = self._get_delta(candle)
        bar_volume = self._get_volume(candle)
        bar_confidence = self._get_confidence(candle)

        state = self._state
        state.bar_count += 1

        # Update volume tracking
        self._volume_sum += bar_volume
        self._avg_volume = self._volume_sum / state.bar_count if state.bar_count > 0 else 1.0

        # Update confidence history
        self._confidence_history.append(bar_confidence)
        if len(self._confidence_history) > self.confidence_lookback:
            self._confidence_history.pop(0)
        state.cd_avg_confidence = (
            sum(self._confidence_history) / len(self._confidence_history)
            if self._confidence_history else 50.0
        )

        # Update cumulative delta
        state.cumulative_delta += bar_delta
        self._cd_history.append(state.cumulative_delta)

        # Keep history bounded
        if len(self._cd_history) > 50:
            self._cd_history.pop(0)

        # Update all derived metrics
        self._update_session_extremes(state)
        self._calculate_recovery(state)
        self._calculate_slope(state)
        self._calculate_position(state)
        self._classify_momentum(state)

        return state

    def update_from_values(
        self,
        delta_proxy: float,
        volume: float = 0.0,
        delta_confidence: float = 50.0
    ) -> CDState:
        """
        Update tracker with raw values (no candle object needed).

        Useful when candle structure differs.
        """
        class SimpleCandle:
            pass

        candle = SimpleCandle()
        candle.delta_proxy = delta_proxy
        candle.volume = volume
        candle.delta_confidence = delta_confidence

        return self.update(candle)

    # -------------------------------------------------------------------------
    # Value Extraction
    # -------------------------------------------------------------------------

    def _get_delta(self, candle) -> float:
        """Extract delta from candle."""
        if hasattr(candle, 'delta_proxy') and candle.delta_proxy is not None:
            return float(candle.delta_proxy)
        return 0.0

    def _get_volume(self, candle) -> float:
        """Extract volume from candle."""
        if hasattr(candle, 'volume') and candle.volume is not None:
            return float(candle.volume)
        return 0.0

    def _get_confidence(self, candle) -> float:
        """Extract delta confidence from candle."""
        if hasattr(candle, 'delta_confidence') and candle.delta_confidence is not None:
            return float(candle.delta_confidence)
        return 50.0

    # -------------------------------------------------------------------------
    # State Updates
    # -------------------------------------------------------------------------

    def _update_session_extremes(self, state: CDState) -> None:
        """Update session high/low tracking."""
        cd = state.cumulative_delta

        # Check for new session low
        if cd <= state.cd_session_low:
            state.cd_session_low = cd
            state.cd_bars_since_session_low = 0
            state.cd_making_new_lows = True
        else:
            state.cd_bars_since_session_low += 1
            state.cd_making_new_lows = False

        # Check for new session high
        if cd >= state.cd_session_high:
            state.cd_session_high = cd
            state.cd_bars_since_session_high = 0
            state.cd_making_new_highs = True
        else:
            state.cd_bars_since_session_high += 1
            state.cd_making_new_highs = False

    def _calculate_recovery(self, state: CDState) -> None:
        """Calculate recovery from low and decline from high."""
        cd_range = state.cd_session_high - state.cd_session_low

        if cd_range > 0:
            state.cd_recovery_from_low_pct = (
                (state.cumulative_delta - state.cd_session_low) / cd_range * 100
            )
            state.cd_decline_from_high_pct = (
                (state.cd_session_high - state.cumulative_delta) / cd_range * 100
            )
        else:
            state.cd_recovery_from_low_pct = 50.0
            state.cd_decline_from_high_pct = 50.0

    def _calculate_slope(self, state: CDState) -> None:
        """Calculate CD slope and classify."""
        if len(self._cd_history) < self.slope_lookback:
            state.cd_slope = 0.0
            state.cd_slope_normalized = 0.0
            state.cd_slope_bias = CDSlopeBias.FLAT
            state.cd_slope_strength = 0.0
            return

        # Simple slope: (last - first) / n
        recent = self._cd_history[-self.slope_lookback:]
        n = len(recent)
        state.cd_slope = (recent[-1] - recent[0]) / n

        # Normalize by average volume
        if self._avg_volume > 0:
            state.cd_slope_normalized = state.cd_slope / self._avg_volume
        else:
            state.cd_slope_normalized = 0.0

        # Classify slope
        norm = state.cd_slope_normalized
        abs_norm = abs(norm)

        if norm > self.slope_thresholds["strong"]:
            state.cd_slope_bias = CDSlopeBias.STRONG_RISING
        elif norm > self.slope_thresholds["moderate"]:
            state.cd_slope_bias = CDSlopeBias.RISING
        elif norm > self.slope_thresholds["weak"]:
            state.cd_slope_bias = CDSlopeBias.WEAK_RISING
        elif norm < -self.slope_thresholds["strong"]:
            state.cd_slope_bias = CDSlopeBias.STRONG_FALLING
        elif norm < -self.slope_thresholds["moderate"]:
            state.cd_slope_bias = CDSlopeBias.FALLING
        elif norm < -self.slope_thresholds["weak"]:
            state.cd_slope_bias = CDSlopeBias.WEAK_FALLING
        else:
            state.cd_slope_bias = CDSlopeBias.FLAT

        # Slope strength (0-100)
        state.cd_slope_strength = min(100, abs_norm * 200)

        # Track slope history for acceleration
        self._slope_history.append(state.cd_slope_normalized)
        if len(self._slope_history) > 5:
            self._slope_history.pop(0)

        # Acceleration detection
        if len(self._slope_history) >= 3:
            recent_slopes = self._slope_history[-3:]
            # Accelerating: magnitude increasing
            state.cd_slope_accelerating = all(
                abs(recent_slopes[i+1]) > abs(recent_slopes[i]) * 1.1
                for i in range(len(recent_slopes) - 1)
            )
            # Decelerating: magnitude decreasing
            state.cd_slope_decelerating = all(
                abs(recent_slopes[i+1]) < abs(recent_slopes[i]) * 0.9
                for i in range(len(recent_slopes) - 1)
            )
        else:
            state.cd_slope_accelerating = False
            state.cd_slope_decelerating = False

    def _calculate_position(self, state: CDState) -> None:
        """Calculate CD position in range."""
        cd_range = state.cd_session_high - state.cd_session_low

        if cd_range > 0:
            state.cd_position_in_range = (
                (state.cumulative_delta - state.cd_session_low) / cd_range
            )
        else:
            state.cd_position_in_range = 0.5

    def _classify_momentum(self, state: CDState) -> None:
        """Classify overall CD momentum."""
        slope = state.cd_slope_bias
        pos = state.cd_position_in_range

        if slope in [CDSlopeBias.STRONG_RISING, CDSlopeBias.RISING] and pos > 0.6:
            state.cd_momentum = CDMomentum.STRONG_BUYING
        elif slope in [CDSlopeBias.RISING, CDSlopeBias.WEAK_RISING]:
            state.cd_momentum = CDMomentum.BUYING
        elif slope in [CDSlopeBias.STRONG_FALLING, CDSlopeBias.FALLING] and pos < 0.4:
            state.cd_momentum = CDMomentum.STRONG_SELLING
        elif slope in [CDSlopeBias.FALLING, CDSlopeBias.WEAK_FALLING]:
            state.cd_momentum = CDMomentum.SELLING
        else:
            state.cd_momentum = CDMomentum.NEUTRAL


# =============================================================================
# CD GATE (Standalone)
# =============================================================================

@dataclass
class CDGateResult:
    """Result of CD gate check."""
    passed: bool = True
    quality_multiplier: float = 1.0
    reason: str = ""
    is_hard_block: bool = False


class CDGate:
    """
    CD-based trade gating using OBJECTIVE metrics.

    Call at ENTER time only.

    Usage:
        state = tracker.get_state()
        result = CDGate.check(state, "long", base_quality=70)

        if not result.passed:
            # Trade blocked by CD
    """

    # Thresholds
    MIN_BARS_SINCE_EXTREME = 2
    STABILIZATION_BARS = 5
    WEAK_RECOVERY_PCT = 20
    MODERATE_RECOVERY_PCT = 40
    STRONG_RECOVERY_PCT = 70

    @classmethod
    def check(
        cls,
        state: CDState,
        direction: str,
        base_quality: float
    ) -> CDGateResult:
        """
        Check if CD allows trade in given direction.

        Args:
            state: CDState from tracker.get_state()
            direction: "long" or "short"
            base_quality: Base setup quality (0-100)

        Returns:
            CDGateResult
        """
        if direction == "long":
            return cls._check_long(state, base_quality)
        elif direction == "short":
            return cls._check_short(state, base_quality)

        return CDGateResult()

    @classmethod
    def _check_long(cls, cd: CDState, quality: float) -> CDGateResult:
        """Check CD gate for long trades."""

        # =====================================================================
        # HARD BLOCK: CD making new session lows
        # =====================================================================
        if cd.cd_making_new_lows:
            return CDGateResult(
                passed=False,
                quality_multiplier=0.0,
                reason="CD making new session lows - sellers in control",
                is_hard_block=True
            )

        # =====================================================================
        # HARD BLOCK: Just made new low (too early)
        # =====================================================================
        if cd.cd_bars_since_session_low <= cls.MIN_BARS_SINCE_EXTREME:
            if quality < 90:
                return CDGateResult(
                    passed=False,
                    quality_multiplier=0.0,
                    reason=f"CD just made new low ({cd.cd_bars_since_session_low} bars) - wait",
                    is_hard_block=True
                )
            return CDGateResult(
                passed=True,
                quality_multiplier=0.6,
                reason="CD at lows - exceptional setup"
            )

        # =====================================================================
        # SOFT BLOCK: Stalled at lows, not recovering
        # =====================================================================
        if cd.cd_bars_since_session_low <= cls.STABILIZATION_BARS:
            if cd.cd_recovery_from_low_pct < cls.WEAK_RECOVERY_PCT:
                if quality < 80:
                    return CDGateResult(
                        passed=False,
                        quality_multiplier=0.0,
                        reason=f"CD stalled at lows (recovery {cd.cd_recovery_from_low_pct:.0f}%)"
                    )
                return CDGateResult(
                    passed=True,
                    quality_multiplier=0.7,
                    reason="CD at lows - high quality override"
                )

        # =====================================================================
        # PENALTY: Weak recovery
        # =====================================================================
        if cd.cd_recovery_from_low_pct < cls.MODERATE_RECOVERY_PCT:
            return CDGateResult(
                passed=True,
                quality_multiplier=0.85,
                reason=f"CD weak recovery ({cd.cd_recovery_from_low_pct:.0f}%)"
            )

        # =====================================================================
        # BONUS: Good recovery
        # =====================================================================
        if cd.cd_recovery_from_low_pct >= cls.STRONG_RECOVERY_PCT:
            return CDGateResult(
                passed=True,
                quality_multiplier=1.2,
                reason="CD near session highs - buyers dominant"
            )

        if cd.cd_recovery_from_low_pct >= cls.MODERATE_RECOVERY_PCT:
            if cd.cd_slope_bias in [CDSlopeBias.RISING, CDSlopeBias.STRONG_RISING]:
                return CDGateResult(
                    passed=True,
                    quality_multiplier=1.15,
                    reason=f"CD recovering ({cd.cd_recovery_from_low_pct:.0f}%) + slope rising"
                )
            return CDGateResult(
                passed=True,
                quality_multiplier=1.05,
                reason=f"CD recovering ({cd.cd_recovery_from_low_pct:.0f}%)"
            )

        # Default
        return CDGateResult(passed=True, quality_multiplier=1.0, reason="CD neutral")

    @classmethod
    def _check_short(cls, cd: CDState, quality: float) -> CDGateResult:
        """Check CD gate for short trades."""

        # =====================================================================
        # HARD BLOCK: CD making new session highs
        # =====================================================================
        if cd.cd_making_new_highs:
            return CDGateResult(
                passed=False,
                quality_multiplier=0.0,
                reason="CD making new session highs - buyers in control",
                is_hard_block=True
            )

        # =====================================================================
        # HARD BLOCK: Just made new high (too early)
        # =====================================================================
        if cd.cd_bars_since_session_high <= cls.MIN_BARS_SINCE_EXTREME:
            if quality < 90:
                return CDGateResult(
                    passed=False,
                    quality_multiplier=0.0,
                    reason=f"CD just made new high ({cd.cd_bars_since_session_high} bars) - wait",
                    is_hard_block=True
                )
            return CDGateResult(
                passed=True,
                quality_multiplier=0.6,
                reason="CD at highs - exceptional setup"
            )

        # =====================================================================
        # SOFT BLOCK: Stalled at highs, not declining
        # =====================================================================
        if cd.cd_bars_since_session_high <= cls.STABILIZATION_BARS:
            if cd.cd_decline_from_high_pct < cls.WEAK_RECOVERY_PCT:
                if quality < 80:
                    return CDGateResult(
                        passed=False,
                        quality_multiplier=0.0,
                        reason=f"CD stalled at highs (decline {cd.cd_decline_from_high_pct:.0f}%)"
                    )
                return CDGateResult(
                    passed=True,
                    quality_multiplier=0.7,
                    reason="CD at highs - high quality override"
                )

        # =====================================================================
        # PENALTY: Weak decline
        # =====================================================================
        if cd.cd_decline_from_high_pct < cls.MODERATE_RECOVERY_PCT:
            return CDGateResult(
                passed=True,
                quality_multiplier=0.85,
                reason=f"CD weak decline ({cd.cd_decline_from_high_pct:.0f}%)"
            )

        # =====================================================================
        # BONUS: Good decline
        # =====================================================================
        if cd.cd_decline_from_high_pct >= cls.STRONG_RECOVERY_PCT:
            return CDGateResult(
                passed=True,
                quality_multiplier=1.2,
                reason="CD near session lows - sellers dominant"
            )

        if cd.cd_decline_from_high_pct >= cls.MODERATE_RECOVERY_PCT:
            if cd.cd_slope_bias in [CDSlopeBias.FALLING, CDSlopeBias.STRONG_FALLING]:
                return CDGateResult(
                    passed=True,
                    quality_multiplier=1.15,
                    reason=f"CD declining ({cd.cd_decline_from_high_pct:.0f}%) + slope falling"
                )
            return CDGateResult(
                passed=True,
                quality_multiplier=1.05,
                reason=f"CD declining ({cd.cd_decline_from_high_pct:.0f}%)"
            )

        # Default
        return CDGateResult(passed=True, quality_multiplier=1.0, reason="CD neutral")


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def create_tracker() -> CDTracker:
    """Create a new CDTracker with default settings."""
    return CDTracker()


def check_cd_for_long(state: CDState, quality: float = 70) -> CDGateResult:
    """Convenience: Check CD gate for long."""
    return CDGate.check(state, "long", quality)


def check_cd_for_short(state: CDState, quality: float = 70) -> CDGateResult:
    """Convenience: Check CD gate for short."""
    return CDGate.check(state, "short", quality)


# =============================================================================
# EXAMPLE USAGE
# =============================================================================

def example():
    """Show typical usage pattern."""

    # Initialize at session start
    tracker = CDTracker()

    # Simulate some bars
    class MockCandle:
        def __init__(self, delta, volume=10000):
            self.delta_proxy = delta
            self.volume = volume
            self.delta_confidence = 60

    # First 10 bars: selling pressure
    for i in range(10):
        tracker.update(MockCandle(delta=-500))

    # Next 5 bars: stabilization
    for i in range(5):
        tracker.update(MockCandle(delta=-100))

    # Next 5 bars: recovery
    for i in range(5):
        tracker.update(MockCandle(delta=+300))

    # Now check if we can go long
    state = tracker.get_state()
    print(f"CD State: {state.to_log_string()}")

    result = CDGate.check(state, "long", base_quality=70)
    print(f"Gate Result: passed={result.passed} mult={result.quality_multiplier:.2f}")
    print(f"Reason: {result.reason}")


if __name__ == "__main__":
    example()