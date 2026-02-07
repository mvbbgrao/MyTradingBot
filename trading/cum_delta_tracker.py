"""
Session Flow Tracker (formerly CD Tracker)
==========================================

Tracks both Cumulative Delta (CD) AND Session Volume participation (rvol_cum_20) throughout a session.
Can be queried at any time for current state.

Key Fixes / Upgrades in this drop-in version:
---------------------------------------------
1) ✅ RVOL trend logic fixed:
   - rvol_cum_20 is cumulative, so it rarely decreases.
   - VolumeTrend is now computed from incremental RVOL:
       rvol_inc = max(0, rvol_cum[t] - rvol_cum[t-1])

2) ✅ get_state() returns a real snapshot:
   - returns a deepcopy to prevent external mutation.

3) ✅ Session extremes initialize correctly on bar 1:
   - avoids early-session distortion of CD range and recovery metrics.

4) ✅ Slope divisor corrected:
   - uses (n-1) intervals instead of n points.

5) ✅ Histories upgraded to deque(maxlen=...):
   - avoids O(n) pop(0) behavior and keeps code cleaner.

Design Principles:
1. INDEPENDENT - No dependency on SessionContext
2. STATEFUL - Maintains its own state across bars
3. QUERYABLE - Get state at any time for gate checks
4. SIMPLE INTERFACE - Feed candles, get state
5. COMBINED FLOW - CD + Volume together for complete picture

Usage:
    from session_flow_tracker import SessionFlowTracker, SessionFlowGate

    tracker = SessionFlowTracker()
    tracker.update(candle)
    state = tracker.get_state()
    result = SessionFlowGate.check(state, "long", base_quality=70, setup_type="breakout")
    tracker.reset()
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import List, Optional, Dict, Any
from enum import Enum
from collections import deque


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
    """
    Volume trend over recent bars.

    IMPORTANT: In this tracker, VolumeTrend is computed from incremental RVOL
    (rvol_inc = rvol_cum[t] - rvol_cum[t-1]) because rvol_cum_20 is cumulative.
    """
    SURGING = "surging"        # Incremental RVOL accelerating strongly
    RISING = "rising"          # Incremental RVOL increasing
    STABLE = "stable"          # Incremental RVOL steady
    FADING = "fading"          # Incremental RVOL decreasing
    COLLAPSING = "collapsing"  # Incremental RVOL dropping fast


class FlowQuality(Enum):
    """Combined CD + Volume assessment."""
    EXCELLENT = "excellent"    # Strong CD + Strong Volume
    GOOD = "good"              # Good CD + Good Volume
    MODERATE = "moderate"      # Mixed signals
    WEAK = "weak"              # Weak CD or Weak Volume
    POOR = "poor"              # Weak CD + Weak Volume


# =============================================================================
# FLOW STATE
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
    # SESSION VOLUME TRACKING (rvol_cum_20)
    # =========================================================================

    # Raw volume metrics
    rvol_cum: float = 1.0
    rvol_cum_session_high: float = 1.0
    rvol_cum_session_low: float = 1.0

    # NEW: incremental RVOL (per-bar contribution)
    rvol_inc: float = 0.0
    rvol_inc_avg: float = 0.0

    # Volume classification
    volume_support: VolumeSupport = VolumeSupport.NORMAL
    volume_trend: VolumeTrend = VolumeTrend.STABLE

    # Volume flags (for quick checks)
    has_volume_commitment: bool = True     # rvol_cum >= 1.0
    volume_surging: bool = False           # rvol_cum >= 2.0
    volume_fading: bool = False            # rvol_cum declining AND < 1.0
    volume_supports_breakout: bool = True  # rvol_cum >= 1.2

    # =========================================================================
    # COMBINED FLOW ASSESSMENT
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
            "cd_avg_confidence": round(self.cd_avg_confidence, 1),

            # Volume metrics
            "rvol_cum": round(self.rvol_cum, 2),
            "rvol_cum_high": round(self.rvol_cum_session_high, 2),
            "rvol_cum_low": round(self.rvol_cum_session_low, 2),
            "rvol_inc": round(self.rvol_inc, 4),
            "rvol_inc_avg": round(self.rvol_inc_avg, 4),
            "volume_support": self.volume_support.value,
            "volume_trend": self.volume_trend.value,
            "has_volume_commitment": self.has_volume_commitment,
            "volume_surging": self.volume_surging,
            "volume_fading": self.volume_fading,
            "volume_supports_breakout": self.volume_supports_breakout,

            # Combined flow
            "flow_quality": self.flow_quality.value,
            "cd_volume_aligned": self.cd_volume_aligned,
            "bullish_flow": self.bullish_flow,
            "bearish_flow": self.bearish_flow,
            "divergent_flow": self.divergent_flow,
        }

    def to_log_string(self) -> str:
        """Single line log string."""
        return (
            f"CD={self.cumulative_delta:.0f} "
            f"[{self.cd_session_low:.0f}/{self.cd_session_high:.0f}] "
            f"recovery={self.cd_recovery_from_low_pct:.0f}% "
            f"slope={self.cd_slope_bias.value} | "
            f"RVOL={self.rvol_cum:.2f} "
            f"inc={self.rvol_inc:.4f} "
            f"trend={self.volume_trend.value} "
            f"support={self.volume_support.value} | "
            f"flow={self.flow_quality.value}"
        )

    def write_to(self, notes: List[str], prefix: str = "") -> None:
        """Write to log notes list."""
        p = prefix
        notes.append(f"{p}[FLOW] CD={self.cumulative_delta:.0f} [{self.cd_session_low:.0f}/{self.cd_session_high:.0f}]")
        notes.append(f"{p}[FLOW] cd_recovery={self.cd_recovery_from_low_pct:.0f}% cd_slope={self.cd_slope_bias.value}")
        notes.append(
            f"{p}[FLOW] rvol_cum={self.rvol_cum:.2f} rvol_inc={self.rvol_inc:.4f} "
            f"vol_support={self.volume_support.value} vol_trend={self.volume_trend.value}"
        )
        notes.append(f"{p}[FLOW] flow_quality={self.flow_quality.value} cd_vol_aligned={self.cd_volume_aligned}")


# =============================================================================
# SESSION FLOW TRACKER
# =============================================================================

class SessionFlowTracker:
    """
    Session flow tracker - tracks CD AND volume throughout session.

    Feed it candles, query state when needed.
    """

    def __init__(
        self,
        slope_lookback: int = 5,
        confidence_lookback: int = 3,
        volume_trend_lookback: int = 3,
        slope_thresholds: Optional[Dict[str, float]] = None,
        volume_thresholds: Optional[Dict[str, float]] = None,
    ):
        self.slope_lookback = slope_lookback
        self.confidence_lookback = confidence_lookback
        self.volume_trend_lookback = volume_trend_lookback
        self.initialized = False
        # Slope classification thresholds (normalized)
        self.slope_thresholds = slope_thresholds or {
            "strong": 0.3,
            "moderate": 0.1,
            "weak": 0.03,
        }

        # Volume classification thresholds (based on rvol_cum_20)
        self.volume_thresholds = volume_thresholds or {
            "surging": 2.0,
            "strong": 1.5,
            "moderate": 1.2,
            "normal": 1.0,
            "weak": 0.8,
        }

        self._state = SessionFlowState()

        # Histories (deques)
        self._cd_history = deque(maxlen=50)
        self._slope_history = deque(maxlen=5)
        self._confidence_history = deque(maxlen=self.confidence_lookback)

        self._volume_sum: float = 0.0
        self._avg_volume: float = 1.0

        # Volume histories
        self._rvol_cum_history = deque(maxlen=20)  # optional, still used for logging/extremes
        self._rvol_inc_history = deque(maxlen=20)  # critical: used for trend

        self._prev_rvol_cum: Optional[float] = None

    def reset(self) -> None:
        """Reset tracker for new session."""
        self._state = SessionFlowState()
        self._cd_history = deque(maxlen=50)
        self._slope_history = deque(maxlen=5)
        self._confidence_history = deque(maxlen=self.confidence_lookback)
        self._volume_sum = 0.0
        self._avg_volume = 1.0
        self._rvol_cum_history = deque(maxlen=20)
        self._rvol_inc_history = deque(maxlen=20)
        self._prev_rvol_cum = None

    def get_state(self) -> SessionFlowState:
        """
        Get current flow state snapshot.

        Returns a deepcopy to prevent external modification of internal state.
        """
        return copy.deepcopy(self._state)

    def update(self, candle) -> SessionFlowState:
        """
        Update tracker with new candle.

        candle fields:
            - delta_proxy (required-ish): Bar delta
            - volume (optional): Bar volume
            - delta_confidence (optional)
            - rvol_cum_20 (recommended/required for volume tracking)
        """
        bar_delta = self._get_delta(candle)
        bar_volume = self._get_volume(candle)
        bar_confidence = self._get_confidence(candle)
        rvol_cum = self._get_rvol_cum(candle)

        state = self._state
        state.bar_count += 1

        # Avg volume (for slope normalization)
        self._volume_sum += bar_volume
        self._avg_volume = self._volume_sum / state.bar_count if state.bar_count > 0 else 1.0

        # Confidence avg
        self._confidence_history.append(bar_confidence)
        state.cd_avg_confidence = (
            sum(self._confidence_history) / len(self._confidence_history)
            if self._confidence_history else 50.0
        )

        # Update cumulative delta
        state.cumulative_delta += bar_delta
        self._cd_history.append(state.cumulative_delta)

        # Update CD metrics
        self._update_session_extremes(state)
        self._calculate_recovery(state)
        self._calculate_slope(state)
        self._calculate_position(state)
        self._classify_momentum(state)

        # Update Volume metrics (fixed: trend uses incremental rvol)
        self._update_volume_tracking(state, rvol_cum)

        # Combined flow assessment
        self._calculate_flow_quality(state)

        return state

    def update_from_values(
        self,
        delta_proxy: float,
        volume: float = 0.0,
        delta_confidence: float = 50.0,
        rvol_cum_20: float = 1.0,
    ) -> SessionFlowState:
        """Update tracker with raw values (no candle object needed)."""

        class SimpleCandle:
            pass

        candle = SimpleCandle()
        candle.delta_proxy = delta_proxy
        candle.volume = volume
        candle.delta_confidence = delta_confidence
        candle.rvol_cum_20 = rvol_cum_20

        return self.update(candle)

    # -------------------------------------------------------------------------
    # Value Extraction
    # -------------------------------------------------------------------------

    def _get_delta(self, candle) -> float:
        if hasattr(candle, "delta_proxy") and candle.delta_proxy is not None:
            return float(candle.delta_proxy)
        return 0.0

    def _get_volume(self, candle) -> float:
        if hasattr(candle, "volume") and candle.volume is not None:
            return float(candle.volume)
        return 0.0

    def _get_confidence(self, candle) -> float:
        if hasattr(candle, "delta_confidence") and candle.delta_confidence is not None:
            return float(candle.delta_confidence)
        return 50.0

    def _get_rvol_cum(self, candle) -> float:
        """
        Extract rvol_cum_20 from candle.
        Definition: Cum vol / 20-day avg cum vol at this time.
        """
        if hasattr(candle, "rvol_cum_20") and candle.rvol_cum_20 is not None:
            return float(candle.rvol_cum_20)
        # If missing, default to neutral (keeps backward compatibility),
        # but you may choose to raise instead.
        return 1.0

    # -------------------------------------------------------------------------
    # CD Updates
    # -------------------------------------------------------------------------

    def _update_session_extremes(self, state: SessionFlowState) -> None:
        """Update session high/low tracking with correct bar-1 initialization."""
        cd = state.cumulative_delta

        if state.bar_count == 1:
            state.cd_session_high = cd
            state.cd_session_low = cd
            state.cd_bars_since_session_low = 0
            state.cd_bars_since_session_high = 0
            state.cd_making_new_lows = True
            state.cd_making_new_highs = True
            return

        # New session low
        if cd <= state.cd_session_low:
            state.cd_session_low = cd
            state.cd_bars_since_session_low = 0
            state.cd_making_new_lows = True
        else:
            state.cd_bars_since_session_low += 1
            state.cd_making_new_lows = False

        # New session high
        if cd >= state.cd_session_high:
            state.cd_session_high = cd
            state.cd_bars_since_session_high = 0
            state.cd_making_new_highs = True
        else:
            state.cd_bars_since_session_high += 1
            state.cd_making_new_highs = False

    def _calculate_recovery(self, state: SessionFlowState) -> None:
        cd_range = state.cd_session_high - state.cd_session_low

        if cd_range > 0:
            state.cd_recovery_from_low_pct = (state.cumulative_delta - state.cd_session_low) / cd_range * 100.0
            state.cd_decline_from_high_pct = (state.cd_session_high - state.cumulative_delta) / cd_range * 100.0
        else:
            state.cd_recovery_from_low_pct = 50.0
            state.cd_decline_from_high_pct = 50.0

    def _calculate_slope(self, state: SessionFlowState) -> None:
        if len(self._cd_history) < self.slope_lookback:
            state.cd_slope = 0.0
            state.cd_slope_normalized = 0.0
            state.cd_slope_bias = CDSlopeBias.FLAT
            state.cd_slope_strength = 0.0
            state.cd_slope_accelerating = False
            state.cd_slope_decelerating = False
            return

        recent = list(self._cd_history)[-self.slope_lookback:]
        n = len(recent)

        # Correct divisor: n points span (n-1) intervals
        state.cd_slope = (recent[-1] - recent[0]) / max(1, (n - 1))

        # Normalize by average volume (kept as your original design)
        state.cd_slope_normalized = state.cd_slope / self._avg_volume if self._avg_volume > 0 else 0.0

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

        state.cd_slope_strength = min(100.0, abs_norm * 200.0)

        self._slope_history.append(state.cd_slope_normalized)

        if len(self._slope_history) >= 3:
            recent_slopes = list(self._slope_history)[-3:]
            state.cd_slope_accelerating = all(
                abs(recent_slopes[i + 1]) > abs(recent_slopes[i]) * 1.1
                for i in range(len(recent_slopes) - 1)
            )
            state.cd_slope_decelerating = all(
                abs(recent_slopes[i + 1]) < abs(recent_slopes[i]) * 0.9
                for i in range(len(recent_slopes) - 1)
            )
        else:
            state.cd_slope_accelerating = False
            state.cd_slope_decelerating = False

    def _calculate_position(self, state: SessionFlowState) -> None:
        cd_range = state.cd_session_high - state.cd_session_low
        if cd_range > 0:
            state.cd_position_in_range = (state.cumulative_delta - state.cd_session_low) / cd_range
        else:
            state.cd_position_in_range = 0.5

    def _classify_momentum(self, state: SessionFlowState) -> None:
        """
        Classify CD momentum based on slope direction AND absolute CD level.
        """
        slope = state.cd_slope_bias
        pos = state.cd_position_in_range
        cd = state.cumulative_delta

        # Absolute CD level
        cd_positive = cd > 0
        cd_negative = cd < 0

        # Position in session range
        at_highs = pos > 0.6
        above_mid = pos > 0.4
        at_lows = pos < 0.4
        below_mid = pos < 0.6

        # -----------------------------------------------------------------
        # STRONG_BUYING: Rising slope at highs, OR flat at highs with positive CD
        # -----------------------------------------------------------------
        if slope in (CDSlopeBias.STRONG_RISING, CDSlopeBias.RISING) and pos > 0.6:
            state.cd_momentum = CDMomentum.STRONG_BUYING
        elif slope == CDSlopeBias.FLAT and at_highs and cd_positive:
            state.cd_momentum = CDMomentum.STRONG_BUYING

        # -----------------------------------------------------------------
        # BUYING: Rising slope, OR flat above midpoint with positive CD
        # -----------------------------------------------------------------
        elif slope in (CDSlopeBias.RISING, CDSlopeBias.WEAK_RISING):
            state.cd_momentum = CDMomentum.BUYING
        elif slope == CDSlopeBias.FLAT and above_mid and cd_positive:
            state.cd_momentum = CDMomentum.BUYING

        # -----------------------------------------------------------------
        # STRONG_SELLING: Falling slope at lows, OR flat at lows with negative CD
        # -----------------------------------------------------------------
        elif slope in (CDSlopeBias.STRONG_FALLING, CDSlopeBias.FALLING) and pos < 0.4:
            state.cd_momentum = CDMomentum.STRONG_SELLING
        elif slope == CDSlopeBias.FLAT and at_lows and cd_negative:
            state.cd_momentum = CDMomentum.STRONG_SELLING

        # -----------------------------------------------------------------
        # SELLING: Falling slope, OR flat below midpoint with negative CD
        # -----------------------------------------------------------------
        elif slope in (CDSlopeBias.FALLING, CDSlopeBias.WEAK_FALLING):
            state.cd_momentum = CDMomentum.SELLING
        elif slope == CDSlopeBias.FLAT and below_mid and cd_negative:
            state.cd_momentum = CDMomentum.SELLING

        # -----------------------------------------------------------------
        # NEUTRAL: Everything else
        # -----------------------------------------------------------------
        else:
            state.cd_momentum = CDMomentum.NEUTRAL

    # -------------------------------------------------------------------------
    # Volume Tracking (FIXED)
    # -------------------------------------------------------------------------

    def _update_volume_tracking(self, state: SessionFlowState, rvol_cum: float) -> None:
        """
        Update volume tracking metrics.

        rvol_cum_20 is cumulative (Cum vol / 20d avg cum vol at this time),
        so trend is computed from incremental RVOL:
            rvol_inc = max(0, rvol_cum[t] - rvol_cum[t-1])
        """
        state.rvol_cum = rvol_cum
        self._rvol_cum_history.append(rvol_cum)

        # Session extremes for cumulative RVOL
        if state.bar_count == 1:
            state.rvol_cum_session_high = rvol_cum
            state.rvol_cum_session_low = rvol_cum
        else:
            if rvol_cum > state.rvol_cum_session_high:
                state.rvol_cum_session_high = rvol_cum
            if rvol_cum < state.rvol_cum_session_low:
                state.rvol_cum_session_low = rvol_cum

        # Incremental RVOL
        if self._prev_rvol_cum is None:
            rvol_inc = 0.0
        else:
            rvol_inc = max(0.0, rvol_cum - self._prev_rvol_cum)  # clamp
        self._prev_rvol_cum = rvol_cum

        state.rvol_inc = rvol_inc
        self._rvol_inc_history.append(rvol_inc)
        state.rvol_inc_avg = (
            sum(self._rvol_inc_history) / len(self._rvol_inc_history)
            if self._rvol_inc_history else 0.0
        )

        # Volume support classification (based on cumulative RVOL)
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

        # Trend computed from incremental RVOL (FIX)
        state.volume_trend = self._calculate_volume_trend_from_inc()

        # Convenience flags (now meaningful)
        state.volume_surging = rvol_cum >= thresholds["surging"]

        # Commitment: sufficient session participation AND not collapsing right now
        state.has_volume_commitment = (rvol_cum >= thresholds["normal"]) and (
            state.volume_trend != VolumeTrend.COLLAPSING
        )

        # Fading: incremental participation drying up AND session participation is below normal
        state.volume_fading = (
            state.volume_trend in (VolumeTrend.FADING, VolumeTrend.COLLAPSING)
            and rvol_cum < thresholds["normal"]
        )

        # Breakout support: cumulative participation + incremental not fading/collapsing
        state.volume_supports_breakout = (rvol_cum >= thresholds["moderate"]) and (
            state.volume_trend not in (VolumeTrend.FADING, VolumeTrend.COLLAPSING)
        )

    def _calculate_volume_trend_from_inc(self) -> VolumeTrend:
        """Calculate trend using incremental RVOL, not cumulative."""
        lb = self.volume_trend_lookback
        if len(self._rvol_inc_history) < lb:
            return VolumeTrend.STABLE

        recent = list(self._rvol_inc_history)[-lb:]
        first = recent[0]
        last = recent[-1]

        # If first is ~0, trend pct isn't stable; handle safely
        if first <= 1e-9:
            if last <= 1e-9:
                return VolumeTrend.STABLE
            return VolumeTrend.RISING

        change_pct = (last - first) / first * 100.0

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
    # Combined Flow Assessment
    # -------------------------------------------------------------------------

    def _calculate_flow_quality(self, state: SessionFlowState) -> None:
        cd_bullish = state.cd_momentum in (CDMomentum.STRONG_BUYING, CDMomentum.BUYING)
        cd_bearish = state.cd_momentum in (CDMomentum.STRONG_SELLING, CDMomentum.SELLING)
        cd_neutral = state.cd_momentum == CDMomentum.NEUTRAL

        vol_strong = state.volume_support in (VolumeSupport.SURGING, VolumeSupport.STRONG)
        vol_moderate = state.volume_support == VolumeSupport.MODERATE
        vol_weak = state.volume_support in (VolumeSupport.WEAK, VolumeSupport.VERY_WEAK)
        vol_fading_now = state.volume_trend in (VolumeTrend.FADING, VolumeTrend.COLLAPSING)

        state.bullish_flow = cd_bullish and state.has_volume_commitment
        state.bearish_flow = cd_bearish and state.has_volume_commitment

        # Alignment: directional CD requires non-weak support and non-fading incremental participation
        if cd_bullish or cd_bearish:
            if vol_weak or vol_fading_now:
                state.cd_volume_aligned = False
                state.divergent_flow = True
            else:
                state.cd_volume_aligned = True
                state.divergent_flow = False
        else:
            state.cd_volume_aligned = True
            state.divergent_flow = False

        if (cd_bullish or cd_bearish) and vol_strong and not vol_fading_now:
            state.flow_quality = FlowQuality.EXCELLENT
        elif (cd_bullish or cd_bearish) and vol_moderate and not vol_fading_now:
            state.flow_quality = FlowQuality.GOOD
        elif (cd_bullish or cd_bearish) and state.has_volume_commitment:
            state.flow_quality = FlowQuality.MODERATE
        elif cd_neutral and vol_strong:
            state.flow_quality = FlowQuality.MODERATE
        elif vol_weak or vol_fading_now:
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

    cd_passed: bool = True
    volume_passed: bool = True
    cd_reason: str = ""
    volume_reason: str = ""


# =============================================================================
# FLOW GATE
# =============================================================================

class SessionFlowGate:
    """
    Flow-based trade gating using CD + Volume metrics.

    Call at ENTER time only.
    """

    # CD Thresholds
    MIN_BARS_SINCE_EXTREME = 2
    STABILIZATION_BARS = 5
    WEAK_RECOVERY_PCT = 20
    MODERATE_RECOVERY_PCT = 40
    STRONG_RECOVERY_PCT = 70

    # Volume Thresholds (as in your existing gate)
    RVOL_BLOCK = 1.0
    RVOL_MIN_BREAKOUT = 1.5
    RVOL_MIN_OTHER = 1.2
    RVOL_STRONG = 2.0

    @classmethod
    def check(
        cls,
        state: SessionFlowState,
        direction: str,
        base_quality: float,
        setup_type: str = "unknown",
    ) -> SessionFlowGateResult:
        cd_result = cls._check_cd(state, direction, base_quality)
        vol_result = cls._check_volume(state, direction, base_quality, setup_type)
        return cls._combine_results(cd_result, vol_result, state, setup_type)

    @classmethod
    def _check_cd(cls, state: SessionFlowState, direction: str, quality: float) -> SessionFlowGateResult:
        if direction == "long":
            return cls._check_cd_long(state, quality)
        if direction == "short":
            return cls._check_cd_short(state, quality)
        return SessionFlowGateResult(cd_passed=True)

    @classmethod
    def _check_cd_long(cls, state: SessionFlowState, quality: float) -> SessionFlowGateResult:
        if state.cd_making_new_lows:
            return SessionFlowGateResult(
                passed=False,
                quality_multiplier=0.0,
                reason="CD making new session lows - sellers in control",
                is_hard_block=True,
                cd_passed=False,
                cd_reason="CD making new session lows",
            )

        if state.cd_bars_since_session_low <= cls.MIN_BARS_SINCE_EXTREME:
            if quality < 90:
                return SessionFlowGateResult(
                    passed=False,
                    quality_multiplier=0.0,
                    reason=f"CD just made new low ({state.cd_bars_since_session_low} bars) - wait",
                    is_hard_block=True,
                    cd_passed=False,
                    cd_reason="CD just made new low",
                )
            return SessionFlowGateResult(
                passed=True,
                quality_multiplier=0.6,
                reason="CD at lows - exceptional setup",
                cd_passed=True,
                cd_reason="CD at lows but high quality override",
            )

        if state.cd_bars_since_session_low <= cls.STABILIZATION_BARS:
            if state.cd_recovery_from_low_pct < cls.WEAK_RECOVERY_PCT:
                if quality < 80:
                    return SessionFlowGateResult(
                        passed=False,
                        quality_multiplier=0.0,
                        reason=f"CD stalled at lows (recovery {state.cd_recovery_from_low_pct:.0f}%)",
                        cd_passed=False,
                        cd_reason="CD stalled at lows",
                    )
                return SessionFlowGateResult(
                    passed=True,
                    quality_multiplier=0.7,
                    reason="CD at lows - high quality override",
                    cd_passed=True,
                    cd_reason="CD at lows but high quality override",
                )

        if state.cd_recovery_from_low_pct < cls.MODERATE_RECOVERY_PCT:
            return SessionFlowGateResult(
                passed=True,
                quality_multiplier=0.85,
                reason=f"CD weak recovery ({state.cd_recovery_from_low_pct:.0f}%)",
                cd_passed=True,
                cd_reason="CD weak recovery",
            )

        if state.cd_recovery_from_low_pct >= cls.STRONG_RECOVERY_PCT:
            return SessionFlowGateResult(
                passed=True,
                quality_multiplier=1.2,
                reason="CD near session highs - buyers dominant",
                cd_passed=True,
                cd_reason="CD near session highs",
            )

        if state.cd_recovery_from_low_pct >= cls.MODERATE_RECOVERY_PCT:
            if state.cd_slope_bias in (CDSlopeBias.RISING, CDSlopeBias.STRONG_RISING):
                return SessionFlowGateResult(
                    passed=True,
                    quality_multiplier=1.15,
                    reason=f"CD recovering ({state.cd_recovery_from_low_pct:.0f}%) + slope rising",
                    cd_passed=True,
                    cd_reason="CD recovering with rising slope",
                )
            return SessionFlowGateResult(
                passed=True,
                quality_multiplier=1.05,
                reason=f"CD recovering ({state.cd_recovery_from_low_pct:.0f}%)",
                cd_passed=True,
                cd_reason="CD recovering",
            )

        return SessionFlowGateResult(passed=True, quality_multiplier=1.0, reason="CD neutral", cd_passed=True)

    @classmethod
    def _check_cd_short(cls, state: SessionFlowState, quality: float) -> SessionFlowGateResult:
        if state.cd_making_new_highs:
            return SessionFlowGateResult(
                passed=False,
                quality_multiplier=0.0,
                reason="CD making new session highs - buyers in control",
                is_hard_block=True,
                cd_passed=False,
                cd_reason="CD making new session highs",
            )

        if state.cd_bars_since_session_high <= cls.MIN_BARS_SINCE_EXTREME:
            if quality < 90:
                return SessionFlowGateResult(
                    passed=False,
                    quality_multiplier=0.0,
                    reason=f"CD just made new high ({state.cd_bars_since_session_high} bars) - wait",
                    is_hard_block=True,
                    cd_passed=False,
                    cd_reason="CD just made new high",
                )
            return SessionFlowGateResult(
                passed=True,
                quality_multiplier=0.6,
                reason="CD at highs - exceptional setup",
                cd_passed=True,
                cd_reason="CD at highs but high quality override",
            )

        if state.cd_bars_since_session_high <= cls.STABILIZATION_BARS:
            if state.cd_decline_from_high_pct < cls.WEAK_RECOVERY_PCT:
                if quality < 80:
                    return SessionFlowGateResult(
                        passed=False,
                        quality_multiplier=0.0,
                        reason=f"CD stalled at highs (decline {state.cd_decline_from_high_pct:.0f}%)",
                        cd_passed=False,
                        cd_reason="CD stalled at highs",
                    )
                return SessionFlowGateResult(
                    passed=True,
                    quality_multiplier=0.7,
                    reason="CD at highs - high quality override",
                    cd_passed=True,
                    cd_reason="CD at highs but high quality override",
                )

        if state.cd_decline_from_high_pct < cls.MODERATE_RECOVERY_PCT:
            return SessionFlowGateResult(
                passed=True,
                quality_multiplier=0.85,
                reason=f"CD weak decline ({state.cd_decline_from_high_pct:.0f}%)",
                cd_passed=True,
                cd_reason="CD weak decline",
            )

        if state.cd_decline_from_high_pct >= cls.STRONG_RECOVERY_PCT:
            return SessionFlowGateResult(
                passed=True,
                quality_multiplier=1.2,
                reason="CD near session lows - sellers dominant",
                cd_passed=True,
                cd_reason="CD near session lows",
            )

        if state.cd_decline_from_high_pct >= cls.MODERATE_RECOVERY_PCT:
            if state.cd_slope_bias in (CDSlopeBias.FALLING, CDSlopeBias.STRONG_FALLING):
                return SessionFlowGateResult(
                    passed=True,
                    quality_multiplier=1.15,
                    reason=f"CD declining ({state.cd_decline_from_high_pct:.0f}%) + slope falling",
                    cd_passed=True,
                    cd_reason="CD declining with falling slope",
                )
            return SessionFlowGateResult(
                passed=True,
                quality_multiplier=1.05,
                reason=f"CD declining ({state.cd_decline_from_high_pct:.0f}%)",
                cd_passed=True,
                cd_reason="CD declining",
            )

        return SessionFlowGateResult(passed=True, quality_multiplier=1.0, reason="CD neutral", cd_passed=True)

    # -------------------------------------------------------------------------
    # Volume Gating (now benefits from fixed volume_trend)
    # -------------------------------------------------------------------------

    @classmethod
    def _check_volume(
            cls,
            state: SessionFlowState,
            direction: str,
            quality: float,
            setup_type: str,
    ) -> SessionFlowGateResult:
        is_breakout = setup_type in {
            "breakout", "continuation",
            "breakout_long", "breakout_short",
            "continuation_long", "continuation_short",
        }
        is_inside_bar = setup_type in {"inside_bar_long", "inside_bar_short"}
        is_reversal = setup_type in {
            "reversal", "fade",
            "reversal_long", "reversal_short",
            "two_bar_reversal_long", "two_bar_reversal_short",
        }
        is_pullback = setup_type in {"pullback", "pullback_long", "pullback_short"}

        rvol = state.rvol_cum

        # =====================================================================
        # CD QUALITY OVERRIDE: Relax volume requirements when CD is exceptional
        # =====================================================================
        # When CD metrics are screaming a direction, volume may lag (especially
        # early session) but the move is still valid. Lower the threshold.

        cd_exceptionally_bullish = (
                state.cd_momentum == CDMomentum.STRONG_BUYING and
                state.cd_slope_strength >= 70 and
                state.cd_making_new_highs and
                direction == "long"
        )

        cd_exceptionally_bearish = (
                state.cd_momentum == CDMomentum.STRONG_SELLING and
                state.cd_slope_strength >= 70 and
                state.cd_making_new_lows and
                direction == "short"
        )
        good_quality_bullish = ( 
                quality > 84 and
                direction == "long"
        )

        good_quality_bearish = (
                quality > 84 and
                direction == "short"
        )

        cd_override_active = cd_exceptionally_bullish or cd_exceptionally_bearish

        # Relaxed threshold when CD is exceptional (0.70 vs 0.999)
        effective_rvol_block = 0.70 if cd_override_active else cls.RVOL_BLOCK
        if not cd_override_active:
            # Also allow good quality setups to benefit from a mild override
            if good_quality_bullish or good_quality_bearish:
                effective_rvol_block = 0.85

        # Log the override for debugging
        override_note = ""
        if cd_override_active and rvol < cls.RVOL_BLOCK and rvol >= effective_rvol_block:
            override_note = f" [CD override: {cls.RVOL_BLOCK:.2f}→{effective_rvol_block:.2f}]"

        # =====================================================================
        # BREAKOUT / CONTINUATION - strict volume requirements
        # =====================================================================
        if is_breakout:
            if rvol < effective_rvol_block:
                return SessionFlowGateResult(
                    passed=False,
                    quality_multiplier=0.0,
                    reason=f"Breakout blocked - no volume (rvol_cum={rvol:.2f} < {effective_rvol_block:.2f})",
                    is_hard_block=True,
                    volume_passed=False,
                    volume_reason=f"Breakout needs volume >= {effective_rvol_block:.2f}",
                )
            elif rvol < 1.2:
                # Passed the block but still below ideal - penalize unless CD override
                if cd_override_active:
                    return SessionFlowGateResult(
                        passed=True,
                        quality_multiplier=0.95,
                        reason=f"Breakout with low volume but strong CD (rvol_cum={rvol:.2f}){override_note}",
                        volume_passed=True,
                        volume_reason=f"CD override compensates for low volume (95%)",
                    )
                return SessionFlowGateResult(
                    passed=False,
                    quality_multiplier=0.0,
                    reason=f"Breakout blocked - weak volume (rvol_cum={rvol:.2f} < 1.2)",
                    is_hard_block=True,
                    volume_passed=False,
                    volume_reason="Breakout needs volume >= 1.2",
                )
            elif rvol < cls.RVOL_MIN_BREAKOUT:
                mult = 0.85 if rvol < 1.35 else 1.0
                return SessionFlowGateResult(
                    passed=True,
                    quality_multiplier=mult,
                    reason=f"Breakout with moderate volume (rvol_cum={rvol:.2f} < {cls.RVOL_MIN_BREAKOUT})",
                    volume_passed=True,
                    volume_reason=f"Below ideal breakout volume ({mult:.0%})",
                )

        # =====================================================================
        # INSIDE BAR
        # =====================================================================
        if is_inside_bar:
            if rvol < effective_rvol_block:
                return SessionFlowGateResult(
                    passed=False,
                    quality_multiplier=0.0,
                    reason=f"Inside bar blocked - no volume (rvol_cum={rvol:.2f} < {effective_rvol_block:.2f})",
                    is_hard_block=True,
                    volume_passed=False,
                    volume_reason=f"Inside bar breakout needs volume >= {effective_rvol_block:.2f}",
                )
            elif rvol < cls.RVOL_MIN_OTHER:
                mult = 0.95 if cd_override_active else 0.9
                return SessionFlowGateResult(
                    passed=True,
                    quality_multiplier=mult,
                    reason=f"Inside bar with weak volume (rvol_cum={rvol:.2f} < {cls.RVOL_MIN_OTHER}){override_note}",
                    volume_passed=True,
                    volume_reason=f"Below ideal inside bar volume ({mult:.0%})",
                )
            elif rvol < cls.RVOL_MIN_BREAKOUT:
                return SessionFlowGateResult(
                    passed=True,
                    quality_multiplier=0.95,
                    reason=f"Inside bar with moderate volume (rvol_cum={rvol:.2f})",
                    volume_passed=True,
                    volume_reason="Moderate volume (90%)",
                )

        # =====================================================================
        # PULLBACK
        # =====================================================================
        if is_pullback:
            if rvol < effective_rvol_block:
                return SessionFlowGateResult(
                    passed=False,
                    quality_multiplier=0.0,
                    reason=f"Pullback blocked - no volume (rvol_cum={rvol:.2f} < {effective_rvol_block:.2f})",
                    is_hard_block=True,
                    volume_passed=False,
                    volume_reason=f"Pullback needs volume >= {effective_rvol_block:.2f}",
                )
            elif rvol < cls.RVOL_MIN_OTHER:
                mult = 0.95 if cd_override_active else 0.90
                return SessionFlowGateResult(
                    passed=True,
                    quality_multiplier=mult,
                    reason=f"Pullback with weak volume (rvol_cum={rvol:.2f} < {cls.RVOL_MIN_OTHER}){override_note}",
                    volume_passed=True,
                    volume_reason=f"Below ideal pullback volume ({mult:.0%})",
                )
            elif rvol < cls.RVOL_MIN_BREAKOUT:
                return SessionFlowGateResult(
                    passed=True,
                    quality_multiplier=0.95,
                    reason=f"Pullback with moderate volume (rvol_cum={rvol:.2f})",
                    volume_passed=True,
                    volume_reason="Moderate volume (90%)",
                )

        # =====================================================================
        # REVERSAL
        # =====================================================================
        if is_reversal:
            if rvol < effective_rvol_block:
                return SessionFlowGateResult(
                    passed=False,
                    quality_multiplier=0.0,
                    reason=f"Reversal blocked - no volume (rvol_cum={rvol:.2f} < {effective_rvol_block:.2f})",
                    is_hard_block=True,
                    volume_passed=False,
                    volume_reason=f"Reversal needs volume >= {effective_rvol_block:.2f}",
                )
            elif rvol < cls.RVOL_MIN_OTHER:
                mult = 0.95 if cd_override_active else 0.9
                return SessionFlowGateResult(
                    passed=True,
                    quality_multiplier=mult,
                    reason=f"Reversal with weak volume (rvol_cum={rvol:.2f} < {cls.RVOL_MIN_OTHER}){override_note}",
                    volume_passed=True,
                    volume_reason=f"Below ideal reversal volume ({mult:.0%})",
                )
            elif rvol < cls.RVOL_MIN_BREAKOUT:
                return SessionFlowGateResult(
                    passed=True,
                    quality_multiplier=0.95,
                    reason=f"Reversal with moderate volume (rvol_cum={rvol:.2f})",
                    volume_passed=True,
                    volume_reason="Moderate volume (95%)",
                )

        # =====================================================================
        # UNKNOWN / NONE setup type
        # =====================================================================
        if setup_type in {"none", "unknown", ""}:
            if rvol < effective_rvol_block:
                return SessionFlowGateResult(
                    passed=False,
                    quality_multiplier=0.0,
                    reason=f"No volume participation (rvol_cum={rvol:.2f} < {effective_rvol_block:.2f})",
                    is_hard_block=True,
                    volume_passed=False,
                    volume_reason=f"Need volume >= {effective_rvol_block:.2f}",
                )
            elif rvol < cls.RVOL_MIN_OTHER:
                mult = 0.95 if cd_override_active else 0.9
                return SessionFlowGateResult(
                    passed=True,
                    quality_multiplier=mult,
                    reason=f"Weak volume (rvol_cum={rvol:.2f}){override_note}",
                    volume_passed=True,
                    volume_reason=f"Weak volume ({mult:.0%})",
                )

        # =====================================================================
        # PENALTY: incremental participation fading
        # =====================================================================
        if state.volume_trend in (VolumeTrend.FADING, VolumeTrend.COLLAPSING):
            return SessionFlowGateResult(
                passed=True,
                quality_multiplier=0.90,
                reason=f"Volume fading (rvol_cum={rvol:.2f}, trend={state.volume_trend.value})",
                volume_passed=True,
                volume_reason="Volume trend fading (80%)",
            )

        # =====================================================================
        # BONUS: strong volume
        # =====================================================================
        if rvol >= cls.RVOL_STRONG:
            return SessionFlowGateResult(
                passed=True,
                quality_multiplier=1.20,
                reason=f"Surging volume (rvol_cum={rvol:.2f})",
                volume_passed=True,
                volume_reason="Volume surging (+20%)",
            )

        if state.volume_support == VolumeSupport.STRONG:
            return SessionFlowGateResult(
                passed=True,
                quality_multiplier=1.12,
                reason=f"Strong volume support (rvol_cum={rvol:.2f})",
                volume_passed=True,
                volume_reason="Strong volume (+12%)",
            )

        if state.volume_support == VolumeSupport.MODERATE:
            return SessionFlowGateResult(
                passed=True,
                quality_multiplier=1.05,
                reason=f"Moderate volume support (rvol_cum={rvol:.2f})",
                volume_passed=True,
                volume_reason="Moderate volume (+5%)",
            )

        return SessionFlowGateResult(
            passed=True,
            quality_multiplier=1.0,
            reason=f"Volume OK (rvol_cum={rvol:.2f})",
            volume_passed=True,
            volume_reason="Volume adequate",
        )

    # -------------------------------------------------------------------------
    # Combine
    # -------------------------------------------------------------------------

    @classmethod
    def _combine_results(
        cls,
        cd_result: SessionFlowGateResult,
        vol_result: SessionFlowGateResult,
        state: SessionFlowState,
        setup_type: str,
    ) -> SessionFlowGateResult:
        if cd_result.is_hard_block:
            return SessionFlowGateResult(
                passed=False,
                quality_multiplier=0.0,
                reason=cd_result.reason,
                is_hard_block=True,
                cd_passed=False,
                volume_passed=vol_result.volume_passed,
                cd_reason=cd_result.cd_reason,
                volume_reason=vol_result.volume_reason,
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
                volume_reason=vol_result.volume_reason,
            )

        if not cd_result.passed or not vol_result.passed:
            return SessionFlowGateResult(
                passed=False,
                quality_multiplier=0.0,
                reason=f"{cd_result.reason}; {vol_result.reason}",
                is_hard_block=False,
                cd_passed=cd_result.passed,
                volume_passed=vol_result.passed,
                cd_reason=cd_result.cd_reason,
                volume_reason=vol_result.volume_reason,
            )

        combined_mult = cd_result.quality_multiplier * vol_result.quality_multiplier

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

        combined_mult = max(0.3, min(1.5, combined_mult))

        return SessionFlowGateResult(
            passed=True,
            quality_multiplier=combined_mult,
            reason=f"{cd_result.reason}; {vol_result.reason}{alignment_note}",
            is_hard_block=False,
            cd_passed=True,
            volume_passed=True,
            cd_reason=cd_result.cd_reason,
            volume_reason=vol_result.volume_reason,
        )


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def create_tracker() -> SessionFlowTracker:
    return SessionFlowTracker()


def check_flow_for_long(state: SessionFlowState, quality: float = 70, setup_type: str = "unknown") -> SessionFlowGateResult:
    return SessionFlowGate.check(state, "long", quality, setup_type)


def check_flow_for_short(state: SessionFlowState, quality: float = 70, setup_type: str = "unknown") -> SessionFlowGateResult:
    return SessionFlowGate.check(state, "short", quality, setup_type)


# =============================================================================
# BACKWARD COMPATIBILITY ALIASES
# =============================================================================

CDTracker = SessionFlowTracker
CDState = SessionFlowState
CDGate = SessionFlowGate
CDGateResult = SessionFlowGateResult


# =============================================================================
# EXAMPLE USAGE
# =============================================================================

def example():
    """Show typical usage pattern with volume tracking."""

    tracker = SessionFlowTracker()

    class MockCandle:
        def __init__(self, delta, volume=10000, rvol_cum_20=1.0):
            self.delta_proxy = delta
            self.volume = volume
            self.delta_confidence = 60
            self.rvol_cum_20 = rvol_cum_20

    print("=" * 70)
    print("SCENARIO 1: Strong move with volume (building participation)")
    print("=" * 70)

    tracker.reset()
    for i in range(10):
        rvol = 2.5 + i * 0.1
        tracker.update(MockCandle(delta=+800, rvol_cum_20=rvol))

    state = tracker.get_state()
    print(f"State: {state.to_log_string()}")

    result = SessionFlowGate.check(state, "long", base_quality=70, setup_type="breakout")
    print(f"Breakout Long: passed={result.passed} mult={result.quality_multiplier:.2f}")
    print(f"Reason: {result.reason}")

    print("\n" + "=" * 70)
    print("SCENARIO 2: Move without volume (low participation + fading increments)")
    print("=" * 70)

    tracker.reset()
    # cumulative can still rise slowly; we simulate tiny increments that shrink
    rvol = 0.95
    for i in range(10):
        rvol += max(0.0, 0.03 - i * 0.004)  # shrinking increments
        tracker.update(MockCandle(delta=+300, rvol_cum_20=rvol))

    state = tracker.get_state()
    print(f"State: {state.to_log_string()}")

    result = SessionFlowGate.check(state, "long", base_quality=70, setup_type="breakout")
    print(f"Breakout Long: passed={result.passed} mult={result.quality_multiplier:.2f}")
    print(f"Reason: {result.reason}")

    print("\n" + "=" * 70)
    print("SCENARIO 3: Divergent flow (CD bullish, participation fading)")
    print("=" * 70)

    tracker.reset()
    rvol = 1.6
    for i in range(10):
        rvol += max(0.0, 0.08 - i * 0.01)  # increments fade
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
