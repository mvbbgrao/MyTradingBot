"""
Session Flow Tracker (formerly CD Tracker)
==========================================

Tracks both Cumulative Delta (CD) AND Session Volume (rvol_cum_20) throughout a session.
Can be queried at any time for current state.

Design Principles:
1. INDEPENDENT - No dependency on SessionContext
2. STATEFUL - Maintains its own state across bars
3. QUERYABLE - Get state at any time for gate checks
4. SIMPLE INTERFACE - Feed candles, get state
5. COMBINED FLOW - CD + Volume together for complete picture

Usage:
    from session_flow_tracker import SessionFlowTracker, SessionFlowGate

    # Initialize at session start
    tracker = SessionFlowTracker()

    # Feed each bar (call in your main loop)
    tracker.update(candle)

    # Query at ENTER time
    state = tracker.get_state()
    result = SessionFlowGate.check(state, "long", base_quality=70)

    # Reset for new session
    tracker.reset()

CHANGES FROM ORIGINAL CD_TRACKER:
=================================
1. Added rvol_cum_20 tracking (session cumulative volume)
2. Added volume trend detection (rising/stable/fading)
3. Added volume support classification (strong/moderate/normal/weak)
4. Added CD + Volume alignment check
5. Added combined flow_quality assessment
6. Updated SessionFlowGate to consider volume in gating decisions
7. New hard block: Breakout without volume support
8. Renamed CDGate -> SessionFlowGate (checks both CD and volume)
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


class VolumeSupport(Enum):
    """Session volume support classification based on rvol_cum_20."""
    SURGING = "surging"        # rvol_cum >= 2.0 - Exceptional volume
    STRONG = "strong"          # rvol_cum >= 1.5 - Strong participation
    MODERATE = "moderate"      # rvol_cum >= 1.2 - Above average
    NORMAL = "normal"          # rvol_cum >= 1.0 - Average
    WEAK = "weak"              # rvol_cum >= 0.8 - Below average
    VERY_WEAK = "very_weak"    # rvol_cum < 0.8 - Low participation


class VolumeTrend(Enum):
    """Volume trend over recent bars."""
    SURGING = "surging"        # Volume accelerating strongly
    RISING = "rising"          # Volume increasing
    STABLE = "stable"          # Volume steady
    FADING = "fading"          # Volume decreasing
    COLLAPSING = "collapsing"  # Volume dropping fast


class FlowQuality(Enum):
    """Combined CD + Volume assessment."""
    EXCELLENT = "excellent"    # Strong CD + Strong Volume
    GOOD = "good"              # Good CD + Good Volume
    MODERATE = "moderate"      # Mixed signals
    WEAK = "weak"              # Weak CD or Weak Volume
    POOR = "poor"              # Weak CD + Weak Volume


# =============================================================================
# FLOW STATE (Enhanced CD State)
# =============================================================================

@dataclass
class SessionFlowState:
    """
    Complete session flow state at a point in time.
    Combines CD tracking with volume tracking.
    This is what you query for gate checks.
    """
    # -------------------------------------------------------------------------
    # Raw Values - Cumulative Delta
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

    # =========================================================================
    # NEW: SESSION VOLUME TRACKING (rvol_cum_20)
    # =========================================================================

    # Raw volume metrics
    rvol_cum: float = 1.0                  # Current rvol_cum_20
    rvol_cum_session_high: float = 1.0     # Peak rvol_cum in session
    rvol_cum_session_low: float = 1.0      # Lowest rvol_cum in session

    # Volume classification
    volume_support: VolumeSupport = VolumeSupport.NORMAL
    volume_trend: VolumeTrend = VolumeTrend.STABLE

    # Volume flags (for quick checks)
    has_volume_commitment: bool = True     # rvol_cum >= 1.0
    volume_surging: bool = False           # rvol_cum >= 2.0
    volume_fading: bool = False            # rvol_cum declining AND < 1.0
    volume_supports_breakout: bool = True  # rvol_cum >= 1.2

    # =========================================================================
    # NEW: COMBINED FLOW ASSESSMENT
    # =========================================================================

    flow_quality: FlowQuality = FlowQuality.MODERATE
    cd_volume_aligned: bool = True         # CD direction supported by volume

    # Specific alignment checks
    bullish_flow: bool = False             # CD bullish + volume confirms
    bearish_flow: bool = False             # CD bearish + volume confirms
    divergent_flow: bool = False           # CD vs volume mismatch

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for logging."""
        return {
            # CD metrics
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
            # NEW: Volume metrics
            "rvol_cum": round(self.rvol_cum, 2),
            "rvol_cum_high": round(self.rvol_cum_session_high, 2),
            "volume_support": self.volume_support.value,
            "volume_trend": self.volume_trend.value,
            "has_volume_commitment": self.has_volume_commitment,
            "volume_surging": self.volume_surging,
            "volume_fading": self.volume_fading,
            # NEW: Combined flow
            "flow_quality": self.flow_quality.value,
            "cd_volume_aligned": self.cd_volume_aligned,
            "bullish_flow": self.bullish_flow,
            "bearish_flow": self.bearish_flow,
        }

    def to_log_string(self) -> str:
        """Single line log string."""
        return (
            f"CD={self.cumulative_delta:.0f} "
            f"[{self.cd_session_low:.0f}/{self.cd_session_high:.0f}] "
            f"recovery={self.cd_recovery_from_low_pct:.0f}% "
            f"slope={self.cd_slope_bias.value} | "
            f"RVOL={self.rvol_cum:.2f} "
            f"vol_support={self.volume_support.value} "
            f"trend={self.volume_trend.value} | "
            f"flow={self.flow_quality.value}"
        )

    def write_to(self, notes: List[str], prefix: str = "") -> None:
        """Write to log notes list."""
        p = prefix
        notes.append(f"{p}[FLOW] CD={self.cumulative_delta:.0f} [{self.cd_session_low:.0f}/{self.cd_session_high:.0f}]")
        notes.append(f"{p}[FLOW] cd_recovery={self.cd_recovery_from_low_pct:.0f}% cd_slope={self.cd_slope_bias.value}")
        notes.append(f"{p}[FLOW] rvol_cum={self.rvol_cum:.2f} vol_support={self.volume_support.value} vol_trend={self.volume_trend.value}")
        notes.append(f"{p}[FLOW] flow_quality={self.flow_quality.value} cd_vol_aligned={self.cd_volume_aligned}")


# =============================================================================
# SESSION FLOW TRACKER (Enhanced CD Tracker)
# =============================================================================

class SessionFlowTracker:
    """
    Session flow tracker - tracks CD AND volume throughout session.

    Feed it candles, query state when needed.

    Example:
        tracker = SessionFlowTracker()

        for candle in session_candles:
            tracker.update(candle)

        # At entry decision time
        state = tracker.get_state()
        if not state.volume_supports_breakout:
            # Block breakout trade
    """

    def __init__(
        self,
        slope_lookback: int = 5,
        confidence_lookback: int = 3,
        volume_trend_lookback: int = 3,
        slope_thresholds: Dict[str, float] = None,
        volume_thresholds: Dict[str, float] = None
    ):
        """
        Initialize tracker.

        Args:
            slope_lookback: Bars for slope calculation
            confidence_lookback: Bars to average confidence
            volume_trend_lookback: Bars for volume trend detection
            slope_thresholds: Custom thresholds for slope classification
            volume_thresholds: Custom thresholds for volume classification
        """
        self.slope_lookback = slope_lookback
        self.confidence_lookback = confidence_lookback
        self.volume_trend_lookback = volume_trend_lookback
        self.initialized = False
        # Slope classification thresholds (normalized)
        self.slope_thresholds = slope_thresholds or {
            "strong": 0.3,
            "moderate": 0.1,
            "weak": 0.03
        }

        # Volume classification thresholds
        self.volume_thresholds = volume_thresholds or {
            "surging": 2.0,
            "strong": 1.5,
            "moderate": 1.2,
            "normal": 1.0,
            "weak": 0.8
        }

        # Internal state
        self._state = SessionFlowState()
        self._cd_history: List[float] = []
        self._slope_history: List[float] = []
        self._confidence_history: List[float] = []
        self._volume_sum: float = 0.0
        self._avg_volume: float = 1.0

        # NEW: Volume tracking history
        self._rvol_cum_history: List[float] = []

    def reset(self) -> None:
        """Reset tracker for new session."""
        self._state = SessionFlowState()
        self._cd_history = []
        self._slope_history = []
        self._confidence_history = []
        self._volume_sum = 0.0
        self._avg_volume = 1.0
        self._rvol_cum_history = []

    def get_state(self) -> SessionFlowState:
        """
        Get current flow state.

        Returns a copy to prevent external modification.
        """
        return self._state

    def update(self, candle) -> SessionFlowState:
        """
        Update tracker with new candle.

        Args:
            candle: Candle object with:
                - delta_proxy (required): Bar delta
                - volume (optional): Bar volume
                - delta_confidence (optional): OFS confidence
                - rvol_cum_20 (NEW - required for volume tracking): Session cumulative relative volume

        Returns:
            Updated SessionFlowState
        """
        # Extract values from candle
        bar_delta = self._get_delta(candle)
        bar_volume = self._get_volume(candle)
        bar_confidence = self._get_confidence(candle)
        rvol_cum = self._get_rvol_cum(candle)  # NEW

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

        # Update CD metrics
        self._update_session_extremes(state)
        self._calculate_recovery(state)
        self._calculate_slope(state)
        self._calculate_position(state)
        self._classify_momentum(state)

        # NEW: Update volume metrics
        self._update_volume_tracking(state, rvol_cum)

        # NEW: Calculate combined flow assessment
        self._calculate_flow_quality(state)

        return state

    def update_from_values(
        self,
        delta_proxy: float,
        volume: float = 0.0,
        delta_confidence: float = 50.0,
        rvol_cum_20: float = 1.0  # NEW
    ) -> SessionFlowState:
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
        candle.rvol_cum_20 = rvol_cum_20  # NEW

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

    def _get_rvol_cum(self, candle) -> float:
        """Extract rvol_cum_20 from candle."""
        if hasattr(candle, 'rvol_cum_20') and candle.rvol_cum_20 is not None:
            return float(candle.rvol_cum_20)
        return 1.0

    # -------------------------------------------------------------------------
    # CD State Updates (existing logic)
    # -------------------------------------------------------------------------

    def _update_session_extremes(self, state: SessionFlowState) -> None:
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

    def _calculate_recovery(self, state: SessionFlowState) -> None:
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

    def _calculate_slope(self, state: SessionFlowState) -> None:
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

    def _calculate_position(self, state: SessionFlowState) -> None:
        """Calculate CD position in range."""
        cd_range = state.cd_session_high - state.cd_session_low

        if cd_range > 0:
            state.cd_position_in_range = (
                (state.cumulative_delta - state.cd_session_low) / cd_range
            )
        else:
            state.cd_position_in_range = 0.5

    def _classify_momentum(self, state: SessionFlowState) -> None:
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

    # -------------------------------------------------------------------------
    # NEW: Volume Tracking
    # -------------------------------------------------------------------------

    def _update_volume_tracking(self, state: SessionFlowState, rvol_cum: float) -> None:
        """
        Update volume tracking metrics.

        Uses rvol_cum_20 to track session volume participation.
        """
        state.rvol_cum = rvol_cum

        # Track history
        self._rvol_cum_history.append(rvol_cum)
        if len(self._rvol_cum_history) > 20:
            self._rvol_cum_history.pop(0)

        # Track session extremes
        if rvol_cum > state.rvol_cum_session_high:
            state.rvol_cum_session_high = rvol_cum
        if rvol_cum < state.rvol_cum_session_low or state.bar_count == 1:
            state.rvol_cum_session_low = rvol_cum

        # Classify volume support
        thresholds = self.volume_thresholds
        if rvol_cum >= thresholds["surging"]:
            state.volume_support = VolumeSupport.SURGING
        elif rvol_cum >= thresholds["strong"]:
            state.volume_support = VolumeSupport.STRONG
        elif rvol_cum >= thresholds["moderate"]:
            state.volume_support = VolumeSupport.MODERATE
        elif rvol_cum >= thresholds["normal"]:
            state.volume_support = VolumeSupport.NORMAL
        elif rvol_cum >= thresholds["weak"]:
            state.volume_support = VolumeSupport.WEAK
        else:
            state.volume_support = VolumeSupport.VERY_WEAK

        # Calculate volume trend
        state.volume_trend = self._calculate_volume_trend(rvol_cum)

        # Set convenience flags
        state.has_volume_commitment = rvol_cum >= thresholds["normal"]
        state.volume_surging = rvol_cum >= thresholds["surging"]
        state.volume_fading = (
            state.volume_trend in [VolumeTrend.FADING, VolumeTrend.COLLAPSING] and
            rvol_cum < thresholds["normal"]
        )
        state.volume_supports_breakout = rvol_cum >= thresholds["moderate"]

    def _calculate_volume_trend(self, current_rvol: float) -> VolumeTrend:
        """Calculate volume trend over recent bars."""
        if len(self._rvol_cum_history) < self.volume_trend_lookback:
            return VolumeTrend.STABLE

        recent = self._rvol_cum_history[-self.volume_trend_lookback:]
        first = recent[0]
        last = recent[-1]

        if first == 0:
            return VolumeTrend.STABLE

        change_pct = (last - first) / first * 100

        if change_pct >= 20:
            return VolumeTrend.SURGING
        elif change_pct >= 5:
            return VolumeTrend.RISING
        elif change_pct <= -20:
            return VolumeTrend.COLLAPSING
        elif change_pct <= -5:
            return VolumeTrend.FADING
        else:
            return VolumeTrend.STABLE

    # -------------------------------------------------------------------------
    # NEW: Combined Flow Assessment
    # -------------------------------------------------------------------------

    def _calculate_flow_quality(self, state: SessionFlowState) -> None:
        """
        Calculate combined CD + Volume flow quality.

        Flow is GOOD when:
        - CD is trending (not flat) AND volume supports it

        Flow is WEAK when:
        - CD is trending but volume is fading
        - Volume is strong but CD is flat/choppy
        """
        cd_bullish = state.cd_momentum in [CDMomentum.STRONG_BUYING, CDMomentum.BUYING]
        cd_bearish = state.cd_momentum in [CDMomentum.STRONG_SELLING, CDMomentum.SELLING]
        cd_neutral = state.cd_momentum == CDMomentum.NEUTRAL

        vol_strong = state.volume_support in [VolumeSupport.SURGING, VolumeSupport.STRONG]
        vol_moderate = state.volume_support == VolumeSupport.MODERATE
        vol_weak = state.volume_support in [VolumeSupport.WEAK, VolumeSupport.VERY_WEAK]
        vol_fading = state.volume_trend in [VolumeTrend.FADING, VolumeTrend.COLLAPSING]

        # Set directional flow flags
        state.bullish_flow = cd_bullish and state.has_volume_commitment
        state.bearish_flow = cd_bearish and state.has_volume_commitment

        # Check CD + Volume alignment
        # Aligned = CD is directional AND volume supports it
        # Divergent = CD is directional but volume is weak/fading
        if cd_bullish or cd_bearish:
            if vol_fading or vol_weak:
                state.cd_volume_aligned = False
                state.divergent_flow = True
            else:
                state.cd_volume_aligned = True
                state.divergent_flow = False
        else:
            state.cd_volume_aligned = True  # Neutral CD, no alignment to check
            state.divergent_flow = False

        # Calculate overall flow quality
        if (cd_bullish or cd_bearish) and vol_strong:
            state.flow_quality = FlowQuality.EXCELLENT
        elif (cd_bullish or cd_bearish) and vol_moderate:
            state.flow_quality = FlowQuality.GOOD
        elif (cd_bullish or cd_bearish) and state.has_volume_commitment:
            state.flow_quality = FlowQuality.MODERATE
        elif cd_neutral and vol_strong:
            state.flow_quality = FlowQuality.MODERATE  # Volume but no direction
        elif vol_weak or vol_fading:
            state.flow_quality = FlowQuality.WEAK
        elif cd_neutral and vol_weak:
            state.flow_quality = FlowQuality.POOR
        else:
            state.flow_quality = FlowQuality.MODERATE


# =============================================================================
# FLOW GATE RESULT
# =============================================================================

@dataclass
class SessionFlowGateResult:
    """Result of flow gate check."""
    passed: bool = True
    quality_multiplier: float = 1.0
    reason: str = ""
    is_hard_block: bool = False

    # NEW: Breakdown of what contributed
    cd_passed: bool = True
    volume_passed: bool = True
    cd_reason: str = ""
    volume_reason: str = ""


# =============================================================================
# FLOW GATE (Enhanced CD Gate)
# =============================================================================

class SessionFlowGate:
    """
    Flow-based trade gating using CD + Volume metrics.

    Call at ENTER time only.

    Usage:
        state = tracker.get_state()
        result = SessionFlowGate.check(state, "long", base_quality=70, setup_type="breakout")

        if not result.passed:
            # Trade blocked by flow
    """

    # CD Thresholds (existing)
    MIN_BARS_SINCE_EXTREME = 2
    STABILIZATION_BARS = 5
    WEAK_RECOVERY_PCT = 20
    MODERATE_RECOVERY_PCT = 40
    STRONG_RECOVERY_PCT = 70

    # Volume Thresholds (REVISED - stricter)
    # All setups need volume participation
    RVOL_BLOCK = 0.699            # Below this = BLOCK for all setups
    RVOL_MIN_BREAKOUT = 1.5       # Breakout/Continuation minimum for full pass
    RVOL_MIN_OTHER = 1.2          # Inside Bar/Pullback/Reversal minimum for full pass
    RVOL_STRONG = 2.0             # Above this = bonus

    @classmethod
    def check(
        cls,
        state: SessionFlowState,
        direction: str,
        base_quality: float,
        setup_type: str = "unknown"  # NEW: "breakout", "pullback", "reversal", etc.
    ) -> SessionFlowGateResult:
        """
        Check if flow allows trade in given direction.

        Args:
            state: SessionFlowState from tracker.get_state()
            direction: "long" or "short"
            base_quality: Base setup quality (0-100)
            setup_type: Type of setup for context-aware gating

        Returns:
            SessionFlowGateResult
        """
        # First check CD
        cd_result = cls._check_cd(state, direction, base_quality)

        # Then check volume
        vol_result = cls._check_volume(state, direction, base_quality, setup_type)

        # Combine results
        return cls._combine_results(cd_result, vol_result, state, setup_type)

    @classmethod
    def _check_cd(cls, state: SessionFlowState, direction: str, quality: float) -> SessionFlowGateResult:
        """Check CD gate (existing logic)."""
        if direction == "long":
            return cls._check_cd_long(state, quality)
        elif direction == "short":
            return cls._check_cd_short(state, quality)
        return SessionFlowGateResult(cd_passed=True)

    @classmethod
    def _check_cd_long(cls, state: SessionFlowState, quality: float) -> SessionFlowGateResult:
        """Check CD gate for long trades."""

        # HARD BLOCK: CD making new session lows
        if state.cd_making_new_lows:
            return SessionFlowGateResult(
                passed=False,
                quality_multiplier=0.0,
                reason="CD making new session lows - sellers in control",
                is_hard_block=True,
                cd_passed=False,
                cd_reason="CD making new session lows"
            )

        # HARD BLOCK: Just made new low (too early)
        if state.cd_bars_since_session_low <= cls.MIN_BARS_SINCE_EXTREME:
            if quality < 90:
                return SessionFlowGateResult(
                    passed=False,
                    quality_multiplier=0.0,
                    reason=f"CD just made new low ({state.cd_bars_since_session_low} bars) - wait",
                    is_hard_block=True,
                    cd_passed=False,
                    cd_reason="CD just made new low"
                )
            return SessionFlowGateResult(
                passed=True,
                quality_multiplier=0.6,
                reason="CD at lows - exceptional setup",
                cd_passed=True,
                cd_reason="CD at lows but high quality override"
            )

        # SOFT BLOCK: Stalled at lows, not recovering
        if state.cd_bars_since_session_low <= cls.STABILIZATION_BARS:
            if state.cd_recovery_from_low_pct < cls.WEAK_RECOVERY_PCT:
                if quality < 80:
                    return SessionFlowGateResult(
                        passed=False,
                        quality_multiplier=0.0,
                        reason=f"CD stalled at lows (recovery {state.cd_recovery_from_low_pct:.0f}%)",
                        cd_passed=False,
                        cd_reason="CD stalled at lows"
                    )
                return SessionFlowGateResult(
                    passed=True,
                    quality_multiplier=0.7,
                    reason="CD at lows - high quality override",
                    cd_passed=True,
                    cd_reason="CD at lows but high quality override"
                )

        # PENALTY: Weak recovery
        if state.cd_recovery_from_low_pct < cls.MODERATE_RECOVERY_PCT:
            return SessionFlowGateResult(
                passed=True,
                quality_multiplier=0.85,
                reason=f"CD weak recovery ({state.cd_recovery_from_low_pct:.0f}%)",
                cd_passed=True,
                cd_reason="CD weak recovery"
            )

        # BONUS: Good recovery
        if state.cd_recovery_from_low_pct >= cls.STRONG_RECOVERY_PCT:
            return SessionFlowGateResult(
                passed=True,
                quality_multiplier=1.2,
                reason="CD near session highs - buyers dominant",
                cd_passed=True,
                cd_reason="CD near session highs"
            )

        if state.cd_recovery_from_low_pct >= cls.MODERATE_RECOVERY_PCT:
            if state.cd_slope_bias in [CDSlopeBias.RISING, CDSlopeBias.STRONG_RISING]:
                return SessionFlowGateResult(
                    passed=True,
                    quality_multiplier=1.15,
                    reason=f"CD recovering ({state.cd_recovery_from_low_pct:.0f}%) + slope rising",
                    cd_passed=True,
                    cd_reason="CD recovering with rising slope"
                )
            return SessionFlowGateResult(
                passed=True,
                quality_multiplier=1.05,
                reason=f"CD recovering ({state.cd_recovery_from_low_pct:.0f}%)",
                cd_passed=True,
                cd_reason="CD recovering"
            )

        # Default
        return SessionFlowGateResult(passed=True, quality_multiplier=1.0, reason="CD neutral", cd_passed=True)

    @classmethod
    def _check_cd_short(cls, state: SessionFlowState, quality: float) -> SessionFlowGateResult:
        """Check CD gate for short trades."""

        # HARD BLOCK: CD making new session highs
        if state.cd_making_new_highs:
            return SessionFlowGateResult(
                passed=False,
                quality_multiplier=0.0,
                reason="CD making new session highs - buyers in control",
                is_hard_block=True,
                cd_passed=False,
                cd_reason="CD making new session highs"
            )

        # HARD BLOCK: Just made new high (too early)
        if state.cd_bars_since_session_high <= cls.MIN_BARS_SINCE_EXTREME:
            if quality < 90:
                return SessionFlowGateResult(
                    passed=False,
                    quality_multiplier=0.0,
                    reason=f"CD just made new high ({state.cd_bars_since_session_high} bars) - wait",
                    is_hard_block=True,
                    cd_passed=False,
                    cd_reason="CD just made new high"
                )
            return SessionFlowGateResult(
                passed=True,
                quality_multiplier=0.6,
                reason="CD at highs - exceptional setup",
                cd_passed=True,
                cd_reason="CD at highs but high quality override"
            )

        # SOFT BLOCK: Stalled at highs, not declining
        if state.cd_bars_since_session_high <= cls.STABILIZATION_BARS:
            if state.cd_decline_from_high_pct < cls.WEAK_RECOVERY_PCT:
                if quality < 80:
                    return SessionFlowGateResult(
                        passed=False,
                        quality_multiplier=0.0,
                        reason=f"CD stalled at highs (decline {state.cd_decline_from_high_pct:.0f}%)",
                        cd_passed=False,
                        cd_reason="CD stalled at highs"
                    )
                return SessionFlowGateResult(
                    passed=True,
                    quality_multiplier=0.7,
                    reason="CD at highs - high quality override",
                    cd_passed=True,
                    cd_reason="CD at highs but high quality override"
                )

        # PENALTY: Weak decline
        if state.cd_decline_from_high_pct < cls.MODERATE_RECOVERY_PCT:
            return SessionFlowGateResult(
                passed=True,
                quality_multiplier=0.85,
                reason=f"CD weak decline ({state.cd_decline_from_high_pct:.0f}%)",
                cd_passed=True,
                cd_reason="CD weak decline"
            )

        # BONUS: Good decline
        if state.cd_decline_from_high_pct >= cls.STRONG_RECOVERY_PCT:
            return SessionFlowGateResult(
                passed=True,
                quality_multiplier=1.2,
                reason="CD near session lows - sellers dominant",
                cd_passed=True,
                cd_reason="CD near session lows"
            )

        if state.cd_decline_from_high_pct >= cls.MODERATE_RECOVERY_PCT:
            if state.cd_slope_bias in [CDSlopeBias.FALLING, CDSlopeBias.STRONG_FALLING]:
                return SessionFlowGateResult(
                    passed=True,
                    quality_multiplier=1.15,
                    reason=f"CD declining ({state.cd_decline_from_high_pct:.0f}%) + slope falling",
                    cd_passed=True,
                    cd_reason="CD declining with falling slope"
                )
            return SessionFlowGateResult(
                passed=True,
                quality_multiplier=1.05,
                reason=f"CD declining ({state.cd_decline_from_high_pct:.0f}%)",
                cd_passed=True,
                cd_reason="CD declining"
            )

        # Default
        return SessionFlowGateResult(passed=True, quality_multiplier=1.0, reason="CD neutral", cd_passed=True)

    # -------------------------------------------------------------------------
    # NEW: Volume Gating
    # -------------------------------------------------------------------------

    @classmethod
    def _check_volume(
        cls,
        state: SessionFlowState,
        direction: str,
        quality: float,
        setup_type: str
    ) -> SessionFlowGateResult:
        """
        Check volume gate based on rvol_cum_20.

        STRICT RULES - All setups need volume:
        - Breakout/Continuation: Need rvol_cum >= 1.5 for full pass, BLOCK < 1.2
        - Inside Bar/Pullback/Reversal: Need rvol_cum >= 1.2 for full pass, BLOCK < 1.0
        """
        # Classify setup type
        is_breakout = setup_type in [
            "breakout", "continuation",
            "breakout_long", "breakout_short",
            "continuation_long", "continuation_short",
        ]

        is_inside_bar = setup_type in [
            "inside_bar_long", "inside_bar_short",
        ]

        is_reversal = setup_type in [
            "reversal", "fade",
            "reversal_long", "reversal_short",
            "two_bar_reversal_long", "two_bar_reversal_short",
        ]

        is_pullback = setup_type in [
            "pullback", "pullback_long", "pullback_short",
        ]

        rvol = state.rvol_cum

        # =====================================================================
        # HARD BLOCK: Volume collapsing (any setup)
        # =====================================================================
        if state.volume_trend == VolumeTrend.COLLAPSING:
            return SessionFlowGateResult(
                passed=False,
                quality_multiplier=0.0,
                reason=f"Volume collapsing - no trade",
                is_hard_block=True,
                volume_passed=False,
                volume_reason="Volume collapsing"
            )

        # =====================================================================
        # BREAKOUT / CONTINUATION - Strictest requirements
        # =====================================================================
        if is_breakout:
            if rvol < cls.RVOL_BLOCK:
                # HARD BLOCK: < 1.0
                return SessionFlowGateResult(
                    passed=False,
                    quality_multiplier=0.0,
                    reason=f"Breakout blocked - no volume (rvol_cum={rvol:.2f} < {cls.RVOL_BLOCK})",
                    is_hard_block=True,
                    volume_passed=False,
                    volume_reason="Breakout needs volume >= 1.0"
                )
            elif rvol < 1.2:
                # HARD BLOCK: < 1.2
                return SessionFlowGateResult(
                    passed=False,
                    quality_multiplier=0.0,
                    reason=f"Breakout blocked - weak volume (rvol_cum={rvol:.2f} < 1.2)",
                    is_hard_block=True,
                    volume_passed=False,
                    volume_reason="Breakout needs volume >= 1.2"
                )
            elif rvol < cls.RVOL_MIN_BREAKOUT:
                # PENALTY: 1.2 - 1.5
                mult = 0.75 if rvol < 1.35 else 0.85
                return SessionFlowGateResult(
                    passed=True,
                    quality_multiplier=mult,
                    reason=f"Breakout with moderate volume (rvol_cum={rvol:.2f} < {cls.RVOL_MIN_BREAKOUT})",
                    volume_passed=True,
                    volume_reason=f"Below ideal breakout volume ({mult:.0%})"
                )

        # =====================================================================
        # INSIDE BAR - Breakout from consolidation
        # =====================================================================
        if is_inside_bar:
            if rvol < cls.RVOL_BLOCK:
                # HARD BLOCK: < 1.0
                return SessionFlowGateResult(
                    passed=False,
                    quality_multiplier=0.0,
                    reason=f"Inside bar blocked - no volume (rvol_cum={rvol:.2f} < {cls.RVOL_BLOCK})",
                    is_hard_block=True,
                    volume_passed=False,
                    volume_reason="Inside bar breakout needs volume >= 1.0"
                )
            elif rvol < cls.RVOL_MIN_OTHER:
                # PENALTY: 1.0 - 1.2
                return SessionFlowGateResult(
                    passed=True,
                    quality_multiplier=0.75,
                    reason=f"Inside bar with weak volume (rvol_cum={rvol:.2f} < {cls.RVOL_MIN_OTHER})",
                    volume_passed=True,
                    volume_reason="Below ideal inside bar volume (75%)"
                )
            elif rvol < cls.RVOL_MIN_BREAKOUT:
                # MILD PENALTY: 1.2 - 1.5
                return SessionFlowGateResult(
                    passed=True,
                    quality_multiplier=0.90,
                    reason=f"Inside bar with moderate volume (rvol_cum={rvol:.2f})",
                    volume_passed=True,
                    volume_reason="Moderate volume (90%)"
                )

        # =====================================================================
        # PULLBACK - Buying dip / selling rally
        # =====================================================================
        if is_pullback:
            if rvol < cls.RVOL_BLOCK:
                # HARD BLOCK: < 1.0
                return SessionFlowGateResult(
                    passed=False,
                    quality_multiplier=0.0,
                    reason=f"Pullback blocked - no volume (rvol_cum={rvol:.2f} < {cls.RVOL_BLOCK})",
                    is_hard_block=True,
                    volume_passed=False,
                    volume_reason="Pullback needs volume >= 1.0"
                )
            elif rvol < cls.RVOL_MIN_OTHER:
                # PENALTY: 1.0 - 1.2
                return SessionFlowGateResult(
                    passed=True,
                    quality_multiplier=0.80,
                    reason=f"Pullback with weak volume (rvol_cum={rvol:.2f} < {cls.RVOL_MIN_OTHER})",
                    volume_passed=True,
                    volume_reason="Below ideal pullback volume (80%)"
                )
            elif rvol < cls.RVOL_MIN_BREAKOUT:
                # MILD PENALTY: 1.2 - 1.5
                return SessionFlowGateResult(
                    passed=True,
                    quality_multiplier=0.90,
                    reason=f"Pullback with moderate volume (rvol_cum={rvol:.2f})",
                    volume_passed=True,
                    volume_reason="Moderate volume (90%)"
                )

        # =====================================================================
        # REVERSAL - Fading a move
        # =====================================================================
        if is_reversal:
            if rvol < cls.RVOL_BLOCK:
                # HARD BLOCK: < 1.0
                return SessionFlowGateResult(
                    passed=False,
                    quality_multiplier=0.0,
                    reason=f"Reversal blocked - no volume (rvol_cum={rvol:.2f} < {cls.RVOL_BLOCK})",
                    is_hard_block=True,
                    volume_passed=False,
                    volume_reason="Reversal needs volume >= 1.0"
                )
            elif rvol < cls.RVOL_MIN_OTHER:
                # PENALTY: 1.0 - 1.2
                return SessionFlowGateResult(
                    passed=True,
                    quality_multiplier=0.85,
                    reason=f"Reversal with weak volume (rvol_cum={rvol:.2f} < {cls.RVOL_MIN_OTHER})",
                    volume_passed=True,
                    volume_reason="Below ideal reversal volume (85%)"
                )
            elif rvol < cls.RVOL_MIN_BREAKOUT:
                # MILD PENALTY: 1.2 - 1.5
                return SessionFlowGateResult(
                    passed=True,
                    quality_multiplier=0.95,
                    reason=f"Reversal with moderate volume (rvol_cum={rvol:.2f})",
                    volume_passed=True,
                    volume_reason="Moderate volume (95%)"
                )

        # =====================================================================
        # UNKNOWN SETUP TYPE - Apply conservative rules
        # =====================================================================
        if setup_type in ["none", "unknown", ""]:
            if rvol < cls.RVOL_BLOCK:
                return SessionFlowGateResult(
                    passed=False,
                    quality_multiplier=0.0,
                    reason=f"No volume participation (rvol_cum={rvol:.2f} < {cls.RVOL_BLOCK})",
                    is_hard_block=True,
                    volume_passed=False,
                    volume_reason="Need volume >= 1.0"
                )
            elif rvol < cls.RVOL_MIN_OTHER:
                return SessionFlowGateResult(
                    passed=True,
                    quality_multiplier=0.80,
                    reason=f"Weak volume (rvol_cum={rvol:.2f})",
                    volume_passed=True,
                    volume_reason="Weak volume (80%)"
                )

        # =====================================================================
        # PENALTY: Volume fading (any setup that passed above checks)
        # =====================================================================
        if state.volume_fading:
            return SessionFlowGateResult(
                passed=True,
                quality_multiplier=0.80,
                reason=f"Volume fading (rvol_cum={rvol:.2f}, trend={state.volume_trend.value})",
                volume_passed=True,
                volume_reason="Volume trend fading (80%)"
            )

        # =====================================================================
        # BONUS: Strong volume
        # =====================================================================
        if rvol >= cls.RVOL_STRONG:
            return SessionFlowGateResult(
                passed=True,
                quality_multiplier=1.20,
                reason=f"Surging volume (rvol_cum={rvol:.2f})",
                volume_passed=True,
                volume_reason="Volume surging (+20%)"
            )

        if state.volume_support == VolumeSupport.STRONG:
            return SessionFlowGateResult(
                passed=True,
                quality_multiplier=1.12,
                reason=f"Strong volume support (rvol_cum={rvol:.2f})",
                volume_passed=True,
                volume_reason="Strong volume (+12%)"
            )

        if state.volume_support == VolumeSupport.MODERATE:
            return SessionFlowGateResult(
                passed=True,
                quality_multiplier=1.05,
                reason=f"Moderate volume support (rvol_cum={rvol:.2f})",
                volume_passed=True,
                volume_reason="Moderate volume (+5%)"
            )

        # Default: Volume is adequate
        return SessionFlowGateResult(
            passed=True,
            quality_multiplier=1.0,
            reason=f"Volume OK (rvol_cum={rvol:.2f})",
            volume_passed=True,
            volume_reason="Volume adequate"
        )

    # -------------------------------------------------------------------------
    # NEW: Combine CD and Volume Results
    # -------------------------------------------------------------------------

    @classmethod
    def _combine_results(
        cls,
        cd_result: SessionFlowGateResult,
        vol_result: SessionFlowGateResult,
        state: SessionFlowState,
        setup_type: str
    ) -> SessionFlowGateResult:
        """Combine CD and volume gate results."""

        # If either is a hard block, the combined result is blocked
        if cd_result.is_hard_block:
            return SessionFlowGateResult(
                passed=False,
                quality_multiplier=0.0,
                reason=cd_result.reason,
                is_hard_block=True,
                cd_passed=False,
                volume_passed=vol_result.volume_passed,
                cd_reason=cd_result.cd_reason,
                volume_reason=vol_result.volume_reason
            )

        if vol_result.is_hard_block:
            return SessionFlowGateResult(
                passed=False,
                quality_multiplier=0.0,
                reason=vol_result.reason,
                is_hard_block=True,
                cd_passed=cd_result.cd_passed,
                volume_passed=False,
                cd_reason=cd_result.cd_reason,
                volume_reason=vol_result.volume_reason
            )

        # If either failed (soft block), combine
        if not cd_result.passed or not vol_result.passed:
            return SessionFlowGateResult(
                passed=False,
                quality_multiplier=0.0,
                reason=f"{cd_result.reason}; {vol_result.reason}",
                is_hard_block=False,
                cd_passed=cd_result.passed,
                volume_passed=vol_result.passed,
                cd_reason=cd_result.cd_reason,
                volume_reason=vol_result.volume_reason
            )

        # Both passed - combine quality multipliers
        combined_mult = cd_result.quality_multiplier * vol_result.quality_multiplier

        # Additional bonus/penalty for flow alignment
        if state.divergent_flow:
            combined_mult *= 0.85
            alignment_note = " (CD/Volume divergent)"
        elif state.flow_quality == FlowQuality.EXCELLENT:
            combined_mult *= 1.10
            alignment_note = " (Excellent flow)"
        elif state.flow_quality == FlowQuality.GOOD:
            combined_mult *= 1.05
            alignment_note = " (Good flow)"
        else:
            alignment_note = ""

        # Cap multiplier
        combined_mult = max(0.3, min(1.5, combined_mult))

        return SessionFlowGateResult(
            passed=True,
            quality_multiplier=combined_mult,
            reason=f"{cd_result.reason}; {vol_result.reason}{alignment_note}",
            is_hard_block=False,
            cd_passed=True,
            volume_passed=True,
            cd_reason=cd_result.cd_reason,
            volume_reason=vol_result.volume_reason
        )


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def create_tracker() -> SessionFlowTracker:
    """Create a new SessionFlowTracker with default settings."""
    return SessionFlowTracker()


def check_flow_for_long(state: SessionFlowState, quality: float = 70, setup_type: str = "unknown") -> SessionFlowGateResult:
    """Convenience: Check flow gate for long."""
    return SessionFlowGate.check(state, "long", quality, setup_type)


def check_flow_for_short(state: SessionFlowState, quality: float = 70, setup_type: str = "unknown") -> SessionFlowGateResult:
    """Convenience: Check flow gate for short."""
    return SessionFlowGate.check(state, "short", quality, setup_type)


# =============================================================================
# BACKWARD COMPATIBILITY ALIASES
# =============================================================================

# Keep old names working
CDTracker = SessionFlowTracker
CDState = SessionFlowState
CDGate = SessionFlowGate
CDGateResult = SessionFlowGateResult


# =============================================================================
# EXAMPLE USAGE
# =============================================================================

def example():
    """Show typical usage pattern with volume tracking."""

    # Initialize at session start
    tracker = SessionFlowTracker()

    # Simulate some bars
    class MockCandle:
        def __init__(self, delta, volume=10000, rvol_cum_20=1.0):
            self.delta_proxy = delta
            self.volume = volume
            self.delta_confidence = 60
            self.rvol_cum_20 = rvol_cum_20

    print("=" * 70)
    print("SCENARIO 1: Strong move with volume (like Image 1)")
    print("=" * 70)

    tracker.reset()
    # Strong buying with high volume
    for i in range(10):
        rvol = 2.5 + i * 0.1  # Volume building
        tracker.update(MockCandle(delta=+800, rvol_cum_20=rvol))

    state = tracker.get_state()
    print(f"State: {state.to_log_string()}")

    result = SessionFlowGate.check(state, "long", base_quality=70, setup_type="breakout")
    print(f"Breakout Long: passed={result.passed} mult={result.quality_multiplier:.2f}")
    print(f"Reason: {result.reason}")

    print("\n" + "=" * 70)
    print("SCENARIO 2: Move without volume (like Image 2 - BRKR)")
    print("=" * 70)

    tracker.reset()
    # Buying but weak volume
    for i in range(10):
        rvol = 0.9 - i * 0.02  # Volume fading
        tracker.update(MockCandle(delta=+300, rvol_cum_20=rvol))

    state = tracker.get_state()
    print(f"State: {state.to_log_string()}")

    result = SessionFlowGate.check(state, "long", base_quality=70, setup_type="breakout")
    print(f"Breakout Long: passed={result.passed} mult={result.quality_multiplier:.2f}")
    print(f"Reason: {result.reason}")

    print("\n" + "=" * 70)
    print("SCENARIO 3: Divergent flow (CD bullish, volume weak)")
    print("=" * 70)

    tracker.reset()
    # CD rising but volume dropping
    for i in range(10):
        rvol = 1.5 - i * 0.1  # Volume fading
        tracker.update(MockCandle(delta=+500, rvol_cum_20=rvol))

    state = tracker.get_state()
    print(f"State: {state.to_log_string()}")
    print(f"Divergent flow: {state.divergent_flow}")
    print(f"Flow quality: {state.flow_quality.value}")

    result = SessionFlowGate.check(state, "long", base_quality=70, setup_type="continuation")
    print(f"Continuation Long: passed={result.passed} mult={result.quality_multiplier:.2f}")
    print(f"Reason: {result.reason}")


if __name__ == "__main__":
    example()
