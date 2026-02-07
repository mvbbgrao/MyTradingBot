"""
Enhanced Session Context and Phase Detection with VWAP Slope

Provides:
- SessionPhase: Granular session phase classification
- SessionContext: Rich session state tracking (IB, extensions, rotations, VWAP slope, etc.)
- SessionContextBuilder: Incremental session state updates
- VWAP slope analysis: Rising/falling/flat classification with acceleration detection
- VWAPTradeFilter: Direction-aware trade filtering based on VWAP slope
- Integration with BarAnalyzer for phase-aware trading signals

Key VWAP Slope Concepts:
- Rising VWAP: Institutional buying, supports longs
- Falling VWAP: Institutional selling, supports shorts
- Accelerating: Slope magnitude increasing (momentum building)
- Decelerating: Slope magnitude decreasing (momentum waning)
- Alignment: VWAP slope matches session directional bias
"""
import math
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Literal
from enum import Enum
from datetime import datetime, time


# =============================================================================
# SESSION PHASE ENUM (Enhanced)
# =============================================================================

class SessionPhase(Enum):
    """
    Granular session phase classification.
    Each phase has different trading characteristics and optimal strategies.
    """
    # Early Session (in order)
    INITIAL_BALANCE = "initial_balance"     # First 15 min - OR forming, NO TRADE
    EARLY_SESSION = "early_session"         # 30-45 min post-open, cautious
    OPENING = "opening"                     # Legacy/standard mode opening

    # Directional Phases
    TREND = "trend"                         # Clear directional move
    STRONG_TREND = "strong_trend"           # Persistent trend with momentum
    IB_EXTENSION = "ib_extension"           # Breaking out of Initial Balance
    BREAKOUT = "breakout"                   # Fresh breakout in progress

    # Consolidation Phases
    BALANCE = "balance"                     # Range-bound, high overlap
    ROTATION = "rotation"                   # Choppy, frequent direction changes

    # Reversion Phases
    MEAN_REVERT = "mean_revert"             # Extended, likely to revert
    FAILED_BREAKOUT = "failed_breakout"     # Breakout failed, reversal setup

    # Late Session
    LATE_SESSION = "late_session"           # Last 60-90 min, different dynamics
    LATE_EXHAUSTION = "late_exhaustion"     # Extended + late = high reversion odds
    LATE_TREND = "late_trend"               # Strong trend into close

    # Unknown/Transition
    TRANSITION = "transition"               # Between phases
    UNKNOWN = "unknown"                     # Insufficient data


class PhaseTradeStyle(Enum):
    """Recommended trading style for each phase"""
    AGGRESSIVE_BREAKOUT = "aggressive_breakout"     # Chase moves, wide stops
    PULLBACK_CONTINUATION = "pullback_continuation" # Wait for pullbacks in trend
    FADE_EXTREMES = "fade_extremes"                 # Fade moves to range edges
    WAIT = "wait"                                   # No clear edge, reduce size
    REVERSION = "reversion"                         # Play mean reversion
    AVOID = "avoid"                                 # Too choppy/risky


class VWAPSlopeBias(Enum):
    """VWAP slope classification"""
    STRONG_RISING = "strong_rising"     # Aggressive institutional buying
    RISING = "rising"                   # Moderate buying pressure
    FLAT = "flat"                       # Balance / no clear direction
    FALLING = "falling"                 # Moderate selling pressure
    STRONG_FALLING = "strong_falling"   # Aggressive institutional selling


class IBOpenZone(Enum):
    """
    Where did the IB candle open relative to EMA39 bands?
    This is a structural signal set at session start.
    """
    ABOVE_UPPER = "above_upper"         # Gap up above upper band - extended
    UPPER_TO_EMA = "upper_to_ema"       # Between upper band and EMA - bullish zone
    AT_EMA = "at_ema"                   # Near EMA - neutral/decision point
    EMA_TO_LOWER = "ema_to_lower"       # Between EMA and lower band - bearish zone
    BELOW_LOWER = "below_lower"         # Gap down below lower band - extended
    UNKNOWN = "unknown"                 # Not yet determined


class IBOpenBias(Enum):
    """Directional bias implied by IB open zone"""
    STRONG_BULLISH = "strong_bullish"   # Open above upper - favor longs after pullback
    BULLISH = "bullish"                 # Open in upper zone - favor longs
    NEUTRAL = "neutral"                 # Open at EMA - no bias
    BEARISH = "bearish"                 # Open in lower zone - favor shorts
    STRONG_BEARISH = "strong_bearish"   # Open below lower - favor shorts after bounce


# =============================================================================
# SESSION CONTEXT DATACLASS (Enhanced with VWAP Slope)
# =============================================================================

@dataclass
class SessionContext:
    """
    Comprehensive session state tracking.
    Updated incrementally as new candles arrive.
    """
    # =========================================================================
    # TIME CONTEXT
    # =========================================================================
    session_date: str = ""                  # YYYY-MM-DD
    current_bar_idx: int = 0                # Current bar index in session
    minutes_since_open: int = 0             # Minutes since RTH open
    minutes_to_close: int = 390             # Minutes until RTH close (default 6.5 hrs)
    bar_timeframe_minutes: int = 15         # Candle timeframe

    # =========================================================================
    # PRICE ANCHORS
    # =========================================================================
    open_price: float = 0.0                 # Session open
    prior_close: float = 0.0                # Prior day close
    hod: float = float("-inf")              # High of day
    lod: float = float("inf")               # Low of day
    hod_idx: int = -1                       # Bar index of HOD
    lod_idx: int = -1                       # Bar index of LOD
    hod_time: Optional[str] = None          # Time of HOD
    lod_time: Optional[str] = None          # Time of LOD

    # =========================================================================
    # INITIAL BALANCE (IB)
    # =========================================================================
    ib_minutes: int = 15                    # IB period (typically 15 min)
    ib_high: float = float("-inf")          # Initial Balance High
    ib_low: float = float("inf")            # Initial Balance Low
    ib_range: float = 0.0                   # IB range
    ib_mid: float = 0.0                     # IB midpoint
    ib_complete: bool = False               # IB period finished
    ib_bars : int = 0                      # Bars counted in IB

    # IB Extensions
    ib_extensions_up: int = 0               # Times price closed above IBH
    ib_extensions_down: int = 0             # Times price closed below IBL
    current_ib_extension: str = "none"      # "above" | "below" | "none"
    max_extension_from_ib: float = 0.0      # Max distance from IB (in ATR)

    # =========================================================================
    # RANGE & VOLATILITY
    # =========================================================================
    daily_atr: float = 0.0                  # Daily ATR for context
    session_range: float = 0.0              # Current HOD - LOD
    range_spent_pct: float = 0.0            # session_range / daily_atr * 100

    avg_bar_range: float = 0.0              # Average bar range this session
    recent_bar_range: float = 0.0           # Recent N bars avg range
    range_expansion: bool = False           # Recent range > avg
    range_contraction: bool = False         # Recent range < avg * 0.7
    normalized_ib_range: float = 0.0      # IB range / daily_atr
    projected_day_high_min : float = 0.0
    projected_day_high_max: float = 0.0
    projected_day_low_min : float = 0.0
    projected_day_low_max : float = 0.0
    # =========================================================================
    # IMPULSE & MOVEMENT TRACKING
    # =========================================================================
    impulse_count: int = 0                  # Total impulse bars (range > threshold)
    bull_impulse_count: int = 0             # Bullish impulses
    bear_impulse_count: int = 0             # Bearish impulses
    last_impulse_idx: int = -1              # Most recent impulse bar
    bars_since_impulse: int = 0             # Bars since last impulse

    strong_impulse_count: int = 0           # Very strong impulses (range > 1.3 ATR)

    # =========================================================================
    # ROTATION & DIRECTION
    # =========================================================================
    rotation_count: int = 0                 # Direction changes
    current_swing_direction: str = "none"   # "up" | "down" | "none"
    swing_bars: int = 0                     # Bars in current swing

    consecutive_bull: int = 0               # Consecutive bull bars
    consecutive_bear: int = 0               # Consecutive bear bars
    max_consecutive_bull: int = 0           # Max consecutive bull this session
    max_consecutive_bear: int = 0           # Max consecutive bear this session

    # =========================================================================
    # TREND MEASUREMENT
    # =========================================================================
    trend_persistence: float = 0.0          # 0-100, higher = more persistent trend
    directional_bias: str = "neutral"       # "bullish" | "bearish" | "neutral"
    bias_strength: float = 0.0              # 0-100

    net_movement: float = 0.0               # Close - Open for session
    net_movement_atr: float = 0.0           # Net movement / ATR

    # =========================================================================
    # BALANCE / OVERLAP MEASUREMENT
    # =========================================================================
    overlap_lookback: int = 8               # Bars to analyze for overlap
    balance_score: float = 0.0              # 0-1, higher = more overlapping/balanced
    recent_balance_score: float = 0.0       # Last N bars balance

    # =========================================================================
    # VWAP CONTEXT (Enhanced with Slope)
    # =========================================================================
    vwap: float = 0.0                       # Current VWAP
    price_vs_vwap: str = "at"               # "above" | "below" | "at"
    distance_from_vwap_atr: float = 0.0     # Distance from VWAP in ATR
    vwap_crosses_today: int = 0             # Times price crossed VWAP
    last_vwap_cross_idx: int = -1           # Last bar that crossed VWAP

    # VWAP Slope (NEW)
    vwap_slope: float = 0.0                 # Raw slope (VWAP change per bar)
    vwap_slope_normalized: float = 0.0      # Slope / ATR (cross-symbol comparable)
    vwap_slope_bias: str = "flat"           # "strong_rising" | "rising" | "flat" | "falling" | "strong_falling"
    vwap_slope_strength: float = 0.0        # 0-100 (magnitude of slope)
    vwap_accelerating: bool = False         # Slope increasing in magnitude
    vwap_decelerating: bool = False         # Slope decreasing (flattening)

    # VWAP Alignment Flags (NEW)
    vwap_trend_aligned: bool = False        # VWAP slope matches directional_bias
    vwap_supports_long: bool = True         # VWAP conditions allow longs
    vwap_supports_short: bool = True        # VWAP conditions allow shorts
    vwap_quality_mult_long: float = 1.0     # Quality multiplier for longs
    vwap_quality_mult_short: float = 1.0    # Quality multiplier for shorts

    # =========================================================================
    # IB OPEN ZONE ANALYSIS (Structural Bias from Session Open)
    # =========================================================================
    # Where did the IB candle open relative to EMA39 bands?
    ib_open_price: float = 0.0              # IB candle open price
    ib_open_ema39: float = 0.0              # EMA39 value at IB open
    ib_open_upper_band: float = 0.0         # Upper band at IB open
    ib_open_lower_band: float = 0.0         # Lower band at IB open

    # Zone classification
    ib_open_zone: str = "unknown"           # IBOpenZone value
    ib_open_zone_bias: str = "neutral"      # IBOpenBias value
    ib_open_distance_to_ema: float = 0.0    # Distance from open to EMA (in ATR)

    # Gap analysis
    ib_open_gap_from_prior: float = 0.0     # Gap from prior close (in ATR)
    ib_open_is_gap_up: bool = False         # True if gapped up
    ib_open_is_gap_down: bool = False       # True if gapped down
    ib_open_is_true_gap: bool = False       # Gap outside prior day range

    # Trade filtering based on IB open zone
    ib_open_favors_long: bool = True        # IB open zone favors longs
    ib_open_favors_short: bool = True       # IB open zone favors shorts
    ib_open_quality_mult_long: float = 1.0  # Quality multiplier for longs
    ib_open_quality_mult_short: float = 1.0 # Quality multiplier for shorts

    # Combined structural bias (IB open + VWAP slope)
    structure_supports_long: bool = True    # Combined: IB open + VWAP
    structure_supports_short: bool = True   # Combined: IB open + VWAP
    structure_quality_mult_long: float = 1.0  # Combined quality mult
    structure_quality_mult_short: float = 1.0 # Combined quality mult

    # =========================================================================
    # BREAKOUT TRACKING
    # =========================================================================
    breakout_active: bool = False           # Currently in breakout mode
    breakout_direction: str = "none"        # "up" | "down" | "none"
    breakout_bar_idx: int = -1              # Bar where breakout started
    breakout_level: float = 0.0             # Level that was broken
    failed_breakouts_up: int = 0            # Failed upside breakouts today
    failed_breakouts_down: int = 0          # Failed downside breakouts today

    # =========================================================================
    # SESSION PHASE
    # =========================================================================
    phase: SessionPhase = SessionPhase.UNKNOWN
    phase_confidence: float = 0.0           # 0-100
    recommended_style: PhaseTradeStyle = PhaseTradeStyle.WAIT
    phase_notes: str = ""                   # Explanation

    def __str__(self) -> str:
        vwap_str = f"VWAP:{self.vwap_slope_bias}({self.vwap_slope_strength:.0f}%)"
        return (f"[{self.phase.value}] "
                f"IB:{self.ib_low:.2f}-{self.ib_high:.2f} "
                f"HOD:{self.hod:.2f} LOD:{self.lod:.2f} "
                f"Range:{self.range_spent_pct:.0f}%ATR "
                f"Balance:{self.balance_score:.2f} "
                f"{vwap_str}")

    def write_to(self, notes: List[str], prefix: str = "") -> None:
        """Write log-friendly session context to notes list"""
        p = f"{prefix}[SESSION] " if prefix else "[SESSION] "

        notes.append(f"{p}phase={self.phase.value} confidence={self.phase_confidence:.0f} style={self.recommended_style.value}")
        notes.append(f"{p}bar_idx={self.current_bar_idx} mins_open={self.minutes_since_open} mins_close={self.minutes_to_close}")

        notes.append(f"{p}[ANCHORS] open={self.open_price:.2f} hod={self.hod:.2f}@{self.hod_idx} lod={self.lod:.2f}@{self.lod_idx}")

        if self.ib_complete:
            notes.append(f"{p}[IB] high={self.ib_high:.2f} low={self.ib_low:.2f} range={self.ib_range:.2f} ext_up={self.ib_extensions_up} ext_down={self.ib_extensions_down}")
        else:
            notes.append(f"{p}[IB] forming... high={self.ib_high:.2f} low={self.ib_low:.2f}")

        notes.append(f"{p}[RANGE] session={self.session_range:.2f} spent_pct={self.range_spent_pct:.1f}% daily_atr={self.daily_atr:.2f}")
        notes.append(f"{p}[IMPULSE] total={self.impulse_count} bull={self.bull_impulse_count} bear={self.bear_impulse_count} since_last={self.bars_since_impulse}")
        notes.append(f"{p}[ROTATION] count={self.rotation_count} swing={self.current_swing_direction} swing_bars={self.swing_bars}")
        notes.append(f"{p}[TREND] persistence={self.trend_persistence:.1f} bias={self.directional_bias} strength={self.bias_strength:.1f}")
        notes.append(f"{p}[BALANCE] score={self.balance_score:.2f} recent={self.recent_balance_score:.2f}")

        # Enhanced VWAP logging
        notes.append(f"{p}[VWAP] price={self.vwap:.2f} price_vs={self.price_vs_vwap} dist_atr={self.distance_from_vwap_atr:.2f} crosses={self.vwap_crosses_today}")
        notes.append(f"{p}[VWAP_SLOPE] bias={self.vwap_slope_bias} strength={self.vwap_slope_strength:.1f} norm={self.vwap_slope_normalized:.4f} accel={self.vwap_accelerating} decel={self.vwap_decelerating}")
        notes.append(f"{p}[VWAP_FILTER] trend_aligned={self.vwap_trend_aligned} long_ok={self.vwap_supports_long}(x{self.vwap_quality_mult_long:.2f}) short_ok={self.vwap_supports_short}(x{self.vwap_quality_mult_short:.2f})")

        # IB Open Zone logging
        if self.ib_open_zone != "unknown":
            gap_str = ""
            if self.ib_open_is_gap_up:
                gap_str = f" GAP_UP({self.ib_open_gap_from_prior:.2f}ATR)"
            elif self.ib_open_is_gap_down:
                gap_str = f" GAP_DOWN({self.ib_open_gap_from_prior:.2f}ATR)"
            notes.append(f"{p}[IB_OPEN] zone={self.ib_open_zone} bias={self.ib_open_zone_bias} dist_ema={self.ib_open_distance_to_ema:.2f}ATR{gap_str}")
            notes.append(f"{p}[IB_OPEN_FILTER] long_ok={self.ib_open_favors_long}(x{self.ib_open_quality_mult_long:.2f}) short_ok={self.ib_open_favors_short}(x{self.ib_open_quality_mult_short:.2f})")

        # Combined structural filter
        notes.append(f"{p}[STRUCTURE] long_ok={self.structure_supports_long}(x{self.structure_quality_mult_long:.2f}) short_ok={self.structure_supports_short}(x{self.structure_quality_mult_short:.2f})")

        if self.breakout_active:
            notes.append(f"{p}[BREAKOUT] active={self.breakout_direction} level={self.breakout_level:.2f} bar={self.breakout_bar_idx}")

        if self.phase_notes:
            notes.append(f"{p}[NOTES] {self.phase_notes}")

    def to_log_dict(self) -> Dict:
        """Return session context as flat dictionary for structured logging"""
        return {
            # Time
            "session_date": self.session_date,
            "bar_idx": self.current_bar_idx,
            "mins_open": self.minutes_since_open,
            "mins_close": self.minutes_to_close,

            # Phase
            "phase": self.phase.value,
            "phase_confidence": round(self.phase_confidence, 1),
            "trade_style": self.recommended_style.value,

            # Anchors
            "open": round(self.open_price, 2),
            "hod": round(self.hod, 2) if self.hod != float("-inf") else None,
            "lod": round(self.lod, 2) if self.lod != float("inf") else None,

            # IB
            "ib_complete": self.ib_complete,
            "ib_high": round(self.ib_high, 2) if self.ib_high != float("-inf") else None,
            "ib_low": round(self.ib_low, 2) if self.ib_low != float("inf") else None,
            "ib_extensions_up": self.ib_extensions_up,
            "ib_extensions_down": self.ib_extensions_down,

            # Range
            "range_spent_pct": round(self.range_spent_pct, 1),
            "daily_atr": round(self.daily_atr, 2),

            # Impulse
            "impulse_count": self.impulse_count,
            "bull_impulse": self.bull_impulse_count,
            "bear_impulse": self.bear_impulse_count,

            # Balance
            "balance_score": round(self.balance_score, 2),
            "rotation_count": self.rotation_count,

            # Trend
            "trend_persistence": round(self.trend_persistence, 1),
            "directional_bias": self.directional_bias,
            "bias_strength": round(self.bias_strength, 1),

            # VWAP (Enhanced)
            "vwap": round(self.vwap, 2),
            "price_vs_vwap": self.price_vs_vwap,
            "distance_from_vwap_atr": round(self.distance_from_vwap_atr, 3),
            "vwap_crosses": self.vwap_crosses_today,
            "vwap_slope_bias": self.vwap_slope_bias,
            "vwap_slope_strength": round(self.vwap_slope_strength, 1),
            "vwap_slope_normalized": round(self.vwap_slope_normalized, 4),
            "vwap_accelerating": self.vwap_accelerating,
            "vwap_decelerating": self.vwap_decelerating,
            "vwap_trend_aligned": self.vwap_trend_aligned,
            "vwap_supports_long": self.vwap_supports_long,
            "vwap_supports_short": self.vwap_supports_short,
            "vwap_quality_mult_long": round(self.vwap_quality_mult_long, 2),
            "vwap_quality_mult_short": round(self.vwap_quality_mult_short, 2),

            # IB Open Zone
            "ib_open_zone": self.ib_open_zone,
            "ib_open_zone_bias": self.ib_open_zone_bias,
            "ib_open_distance_to_ema": round(self.ib_open_distance_to_ema, 2),
            "ib_open_gap_from_prior": round(self.ib_open_gap_from_prior, 2),
            "ib_open_is_gap_up": self.ib_open_is_gap_up,
            "ib_open_is_gap_down": self.ib_open_is_gap_down,
            "ib_open_favors_long": self.ib_open_favors_long,
            "ib_open_favors_short": self.ib_open_favors_short,
            "ib_open_quality_mult_long": round(self.ib_open_quality_mult_long, 2),
            "ib_open_quality_mult_short": round(self.ib_open_quality_mult_short, 2),

            # Combined Structure
            "structure_supports_long": self.structure_supports_long,
            "structure_supports_short": self.structure_supports_short,
            "structure_quality_mult_long": round(self.structure_quality_mult_long, 2),
            "structure_quality_mult_short": round(self.structure_quality_mult_short, 2),
        }

    def to_one_liner(self) -> str:
        """Compact single-line summary"""
        ib_status = f"IB:{self.ib_low:.0f}-{self.ib_high:.0f}" if self.ib_complete else "IB:forming"
        vwap_emoji = {"strong_rising": "⬆️⬆️", "rising": "⬆️", "flat": "➡️", "falling": "⬇️", "strong_falling": "⬇️⬇️"}.get(self.vwap_slope_bias, "")
        return (f"PHASE={self.phase.value} | "
                f"{ib_status} | "
                f"RNG={self.range_spent_pct:.0f}%ATR | "
                f"BAL={self.balance_score:.2f} | "
                f"IMP={self.impulse_count} | "
                f"ROT={self.rotation_count} | "
                f"VWAP={vwap_emoji}{self.vwap_slope_bias}")


# =============================================================================
# VWAP SLOPE CONFIGURATION
# =============================================================================

@dataclass
class VWAPSlopeConfig:
    """Configuration for VWAP slope calculation and filtering"""
    # Slope calculation
    lookback_bars: int = 5                  # Bars to use for slope calculation

    # Thresholds (as fraction of ATR per bar)
    slope_threshold: float = 0.015          # Below this = flat
    strong_slope_threshold: float = 0.035   # Above this = strong

    # Acceleration detection
    acceleration_lookback: int = 3          # Bars to check for acceleration

    # Trade filtering thresholds
    block_strong_counter: bool = True       # Hard block longs on strong falling (& vice versa)
    block_counter_below_vwap: bool = True   # Block longs when falling + price below

    # Quality adjustments
    aligned_quality_boost: float = 1.10     # Boost when VWAP confirms direction
    counter_quality_penalty: float = 0.85   # Penalty for trading against VWAP
    strong_counter_penalty: float = 0.70    # Stronger penalty for strong counter
    decel_counter_allowance: float = 0.95   # Allow counter when decelerating (minor penalty)

    # Early session handling
    early_session_minutes: int = 30         # VWAP slope less reliable before this
    early_session_weight: float = 0.5       # Reduce slope influence in early session


@dataclass
class IBOpenZoneConfig:
    """Configuration for IB open zone analysis and filtering"""
    # EMA band calculation (multiplier of ATR)
    ema_band_multiplier: float = 1.5        # Upper/lower band = EMA +/- (ATR * this)

    # Zone thresholds
    at_ema_tolerance: float = 0.3           # Within this ATR = "at EMA"

    # Gap thresholds
    gap_threshold: float = 0.3              # Gap > this ATR = significant gap
    true_gap_threshold: float = 0.5         # Gap outside prior range threshold

    # Trade filtering based on IB open zone
    # When opening below lower band:
    below_lower_block_longs: bool = False   # Hard block longs (False = penalty only)
    below_lower_long_penalty: float = 0.70  # Quality multiplier for longs
    below_lower_short_boost: float = 1.15   # Quality multiplier for shorts

    # When opening in lower zone (EMA to lower band):
    lower_zone_long_penalty: float = 0.85   # Quality multiplier for longs
    lower_zone_short_boost: float = 1.10    # Quality multiplier for shorts

    # When opening above upper band:
    above_upper_block_shorts: bool = False  # Hard block shorts (False = penalty only)
    above_upper_short_penalty: float = 0.70 # Quality multiplier for shorts
    above_upper_long_boost: float = 1.15    # Quality multiplier for longs

    # When opening in upper zone (upper band to EMA):
    upper_zone_short_penalty: float = 0.85  # Quality multiplier for shorts
    upper_zone_long_boost: float = 1.10     # Quality multiplier for longs

    # Reversal allowance when extended
    allow_reversal_when_extended: bool = True
    extended_reversal_threshold: float = 1.0  # ATR distance for reversal allowance


# =============================================================================
# SESSION CONTEXT BUILDER (Enhanced with VWAP Slope + IB Open Zone)
# =============================================================================

@dataclass
class SessionConfig:
    """Configuration for session context building"""
    # Time settings (in minutes from RTH open)
    ib_period_minutes: int = 60             # Initial Balance period
    early_session_minutes: int = 45         # Early session ends at this point
    late_session_minutes: int = 90          # Late session starts this many mins before close
    rth_duration_minutes: int = 390         # Regular trading hours (6.5 hours)

    # Impulse thresholds (range vs ATR)
    impulse_threshold: float = 1.0          # range_vs_atr >= this = impulse
    strong_impulse_threshold: float = 1.3   # Strong impulse
    weak_bar_threshold: float = 0.5         # Weak/narrow bar

    # Balance/overlap
    overlap_lookback: int = 8               # Bars for overlap calculation
    balance_threshold: float = 0.55         # Balance score >= this = balanced
    chop_rotation_threshold: int = 4        # Rotations >= this = choppy

    # Trend
    trend_impulse_min: int = 3              # Min impulses for trend phase
    trend_persistence_threshold: float = 60  # Persistence >= this = trend

    # Extension thresholds
    extended_atr_threshold: float = 1.5     # Range spent >= this = extended
    exhaustion_atr_threshold: float = 1.25  # Near exhaustion level

    # Breakout
    breakout_hold_bars: int = 3             # Bars to confirm breakout
    failed_breakout_bars: int = 2           # Bars back inside = failed

    # ORB (Opening Range Breakout) mode
    orb_mode: bool = False                  # If True, IB = opening bar only

    # IB Trading controls (NEW)
    allow_ib_trades: bool = True  # Enable/disable IB trades
    ib_quality_penalty: float = 0.6  # Quality multiplier during IB
    ib_min_quality: float = 70  # Minimum quality threshold
    ib_position_mult: float = 0.5  # Position size during IB

    # VWAP Slope config
    vwap_slope: VWAPSlopeConfig = field(default_factory=VWAPSlopeConfig)

    # IB Open Zone config
    ib_open_zone: IBOpenZoneConfig = field(default_factory=IBOpenZoneConfig)

    @classmethod
    def orb_15min(cls) -> "SessionConfig":
        """Preset for 15-min Opening Range Breakout strategy."""
        return cls(
            ib_period_minutes=15,
            early_session_minutes=45,
            orb_mode=True,
            breakout_hold_bars=2,
            failed_breakout_bars=1,
        )

    @classmethod
    def orb_30min(cls) -> "SessionConfig":
        """Preset for 30-min Opening Range."""
        return cls(
            ib_period_minutes=30,
            early_session_minutes=60,
            orb_mode=True,
            breakout_hold_bars=2,
            failed_breakout_bars=1,
        )

    @classmethod
    def standard_60min(cls) -> "SessionConfig":
        """Standard 60-min Initial Balance (default)."""
        return cls(
            ib_period_minutes=60,
            early_session_minutes=60,
            orb_mode=False,
        )


class SessionContextBuilder:
    """
    Builds and updates SessionContext incrementally.
    Call update() for each new candle.
    """

    def __init__(self, config: SessionConfig = None):
        self.config = config or SessionConfig()
        self._prev_close: float = 0.0
        self._prev_direction: str = "none"
        self._prev_vwap_side: str = "none"

        # VWAP slope tracking (NEW)
        self._vwap_history: List[float] = []
        self._vwap_slope_history: List[float] = []

    def create(self,
               session_date: str = "",
               prior_close: float = 0.0,
               daily_atr: float = 0.0,
               bar_timeframe_minutes: int = 15) -> SessionContext:
        """Create a new session context"""
        # Reset VWAP history for new session
        self._vwap_history = []
        self._vwap_slope_history = []

        return SessionContext(
            session_date=session_date,
            prior_close=prior_close,
            daily_atr=daily_atr,
            bar_timeframe_minutes=bar_timeframe_minutes,
            ib_minutes=self.config.ib_period_minutes,
            overlap_lookback=self.config.overlap_lookback,
        )

    def update(self,
               ctx: SessionContext,
               candles: List,
               idx: int,
               ema39: float,
               ema39_upper: float,
               ema39_lower: float,
               prior_high: float ,
               prior_low: float ) -> SessionContext:
        """
        Update session context with new candle.

        Args:
            ctx: Current session context
            candles: List of candles for the session
            idx: Current candle index
            ema39: Current EMA39 value (optional, for IB open zone)
            ema39_upper: Upper band value (optional, calculated if not provided)
            ema39_lower: Lower band value (optional, calculated if not provided)
            prior_high: Prior day high (optional, for gap analysis)
            prior_low: Prior day low (optional, for gap analysis)

        Returns:
            Updated SessionContext
        """
        if idx < 0 or idx >= len(candles):
            return ctx

        c = candles[idx]
        vwap = c.vwap
        # =====================================================================
        # TIME UPDATES
        # =====================================================================
        ctx.current_bar_idx = idx
        ctx.minutes_since_open = (idx + 1) * ctx.bar_timeframe_minutes
        ctx.minutes_to_close = max(0, self.config.rth_duration_minutes - ctx.minutes_since_open)

        # =====================================================================
        # IB OPEN ZONE ANALYSIS (First bar only)
        # =====================================================================
        if idx == 0 and ema39 is not None and ema39 > 0:
            self._calculate_ib_open_zone(ctx, c, ema39, ema39_upper, ema39_lower, prior_high, prior_low)

        # =====================================================================
        # PRICE ANCHOR UPDATES
        # =====================================================================
        if idx == 0:
            ctx.open_price = float(c.open)

        # HOD/LOD tracking
        if c.high > ctx.hod:
            ctx.hod = float(c.high)
            ctx.hod_idx = idx
            ctx.hod_time = str(getattr(c, 'timestamp', ''))

        if c.low < ctx.lod:
            ctx.lod = float(c.low)
            ctx.lod_idx = idx
            ctx.lod_time = str(getattr(c, 'timestamp', ''))

        # Session range
        if ctx.hod != float("-inf") and ctx.lod != float("inf"):
            ctx.session_range = ctx.hod - ctx.lod
            if ctx.daily_atr > 1e-9:
                ctx.range_spent_pct = (ctx.session_range / ctx.daily_atr) * 100

        # Net movement
        ctx.net_movement = c.close - ctx.open_price
        if ctx.daily_atr > 1e-9:
            ctx.net_movement_atr = ctx.net_movement / ctx.daily_atr

        # =====================================================================
        # INITIAL BALANCE UPDATES
        # =====================================================================
        ib_bars = self.config.ib_period_minutes // ctx.bar_timeframe_minutes

        if not ctx.ib_complete and len(candles) >= ib_bars:
            ctx.ib_complete = True
            ctx.ib_bars = ib_bars
            ib_candles = candles[:ib_bars]
            ctx.ib_high = max(c.high for c in ib_candles)
            ctx.ib_low = min(c.low for c in ib_candles)
            ctx.ib_range = ctx.ib_high - ctx.ib_low
            ctx.ib_mid = (ctx.ib_high + ctx.ib_low) / 2

        if not ctx.ib_complete:
            if c.high > ctx.ib_high:
                ctx.ib_high = float(c.high)
            if c.low < ctx.ib_low:
                ctx.ib_low = float(c.low)
        else:
            prev_extension = ctx.current_ib_extension

            if c.close > ctx.ib_high:
                ctx.current_ib_extension = "above"
                if prev_extension != "above":
                    ctx.ib_extensions_up += 1
            elif c.close < ctx.ib_low:
                ctx.current_ib_extension = "below"
                if prev_extension != "below":
                    ctx.ib_extensions_down += 1
            else:
                ctx.current_ib_extension = "none"

            if ctx.daily_atr > 1e-9 and ctx.ib_range > 0:
                if c.high > ctx.ib_high:
                    ext = (c.high - ctx.ib_high) / ctx.daily_atr
                    ctx.max_extension_from_ib = max(ctx.max_extension_from_ib, ext)
                if c.low < ctx.ib_low:
                    ext = (ctx.ib_low - c.low) / ctx.daily_atr
                    ctx.max_extension_from_ib = max(ctx.max_extension_from_ib, ext)

        if ctx.ib_complete and ctx.lod and ctx.hod:
            self.update_projected_day_range(ctx)

        # =====================================================================
        # IMPULSE TRACKING
        # =====================================================================
        bar_range = c.high - c.low
        rva = float(getattr(c, 'range_vs_atr', 0.0) or 0.0)

        if rva == 0 and ctx.daily_atr > 1e-9:
            rva = bar_range / ctx.daily_atr

        is_impulse = rva >= self.config.impulse_threshold
        is_strong_impulse = rva >= self.config.strong_impulse_threshold
        is_bullish = c.close > c.open

        if is_impulse:
            ctx.impulse_count += 1
            ctx.last_impulse_idx = idx
            ctx.bars_since_impulse = 0

            if is_bullish:
                ctx.bull_impulse_count += 1
            elif c.close < c.open:
                ctx.bear_impulse_count += 1

            if is_strong_impulse:
                ctx.strong_impulse_count += 1
        else:
            ctx.bars_since_impulse = idx - ctx.last_impulse_idx if ctx.last_impulse_idx >= 0 else idx

        # =====================================================================
        # CONSECUTIVE BAR TRACKING
        # =====================================================================
        if is_bullish:
            ctx.consecutive_bull += 1
            ctx.consecutive_bear = 0
            ctx.max_consecutive_bull = max(ctx.max_consecutive_bull, ctx.consecutive_bull)
        elif c.close < c.open:
            ctx.consecutive_bear += 1
            ctx.consecutive_bull = 0
            ctx.max_consecutive_bear = max(ctx.max_consecutive_bear, ctx.consecutive_bear)

        # =====================================================================
        # ROTATION / SWING TRACKING
        # =====================================================================
        current_direction = "up" if is_bullish else "down" if c.close < c.open else "none"

        if current_direction != "none":
            if self._prev_direction != "none" and current_direction != self._prev_direction:
                ctx.rotation_count += 1
                ctx.swing_bars = 1
                ctx.current_swing_direction = current_direction
            elif current_direction == ctx.current_swing_direction:
                ctx.swing_bars += 1
            else:
                ctx.current_swing_direction = current_direction
                ctx.swing_bars = 1

            self._prev_direction = current_direction

        # =====================================================================
        # BAR RANGE AVERAGES
        # =====================================================================
        ranges = [candles[i].high - candles[i].low for i in range(idx + 1)]
        ctx.avg_bar_range = sum(ranges) / len(ranges) if ranges else 0

        recent_n = min(5, len(ranges))
        ctx.recent_bar_range = sum(ranges[-recent_n:]) / recent_n if recent_n > 0 else 0

        if ctx.avg_bar_range > 1e-9:
            ctx.range_expansion = ctx.recent_bar_range > ctx.avg_bar_range * 1.2
            ctx.range_contraction = ctx.recent_bar_range < ctx.avg_bar_range * 0.7

        # =====================================================================
        # BALANCE SCORE (overlap calculation)
        # =====================================================================
        ctx.balance_score = self._compute_overlap_score(candles, idx, self.config.overlap_lookback)
        ctx.recent_balance_score = self._compute_overlap_score(candles, idx, 4)

        # =====================================================================
        # TREND PERSISTENCE & DIRECTIONAL BIAS
        # =====================================================================
        ctx.trend_persistence, ctx.directional_bias, ctx.bias_strength = \
            self._compute_trend_metrics(candles, idx, ctx)

        # =====================================================================
        # VWAP CONTEXT (Enhanced with Slope)
        # =====================================================================
        if vwap and vwap > 0:
            ctx.vwap = vwap
            self._vwap_history.append(vwap)

            # Keep rolling window
            max_history = max(10, self.config.vwap_slope.lookback_bars + 2)
            if len(self._vwap_history) > max_history:
                self._vwap_history.pop(0)

            # Distance from VWAP
            if ctx.daily_atr > 1e-9:
                ctx.distance_from_vwap_atr = abs(c.close - vwap) / ctx.daily_atr

            # Price vs VWAP
            tolerance = ctx.daily_atr * 0.1 if ctx.daily_atr > 0 else 0.5
            if c.close > vwap + tolerance:
                new_side = "above"
            elif c.close < vwap - tolerance:
                new_side = "below"
            else:
                new_side = "at"

            if self._prev_vwap_side in ["above", "below"] and new_side != self._prev_vwap_side and new_side != "at":
                ctx.vwap_crosses_today += 1
                ctx.last_vwap_cross_idx = idx

            ctx.price_vs_vwap = new_side
            self._prev_vwap_side = new_side

            # =====================================================================
            # VWAP SLOPE CALCULATION (NEW)
            # =====================================================================
            self._calculate_vwap_slope(ctx)

            # =====================================================================
            # VWAP TRADE FILTERING (NEW)
            # =====================================================================
            self._apply_vwap_trade_filter(ctx)

        # =====================================================================
        # BREAKOUT TRACKING
        # =====================================================================
        self._update_breakout_state(ctx, candles, idx)

        # =====================================================================
        # PHASE CLASSIFICATION
        # =====================================================================
        ctx.phase, ctx.phase_confidence, ctx.recommended_style, ctx.phase_notes = \
            self._classify_phase(ctx, candles, idx)

        self._prev_close = c.close
        return ctx

    def update_projected_day_range(self, ctx: SessionContext,
                              F: float = 0.4,  # ~2.5× target floor
                              k_min: int = 2,
                              k_max: int = 3,
                              atr_floor_mult: float = 1.3,
                              buffer_mode: Literal["ib_frac","none"] = "ib_frac",
                              ib_buffer_frac: float = 0.02):

        """
            Calculate both projected high and low ranges in one call.

            Returns:
                dict with keys:
                - projected_day_high_min, projected_day_high_max (for capping long targets)
                - projected_day_low_min, projected_day_low_max (for capping short targets)

            """
        low_of_day = ctx.lod
        high_of_day = ctx.hod
        daily_atr = ctx.daily_atr
        ib_candle_high =  ctx.ib_high
        ib_candle_low=  ctx.ib_low
        ib_r = max(ib_candle_high - ib_candle_low, 0.0)
        if daily_atr <= 0 or ib_r <= 0:
            return
        ctx.normalized_ib_range = ib_r / daily_atr
        # Floor the IB to avoid tiny IB explosion
        ib_floor = max(ib_r, F * daily_atr)

        # Calculate k multiplier
        k_raw = daily_atr / ib_floor
        k = math.floor(k_raw + 0.25)
        k = max(k_min, min(k_max, k))

        # Buffer
        buffer = (ib_buffer_frac * ib_floor) if buffer_mode == "ib_frac" else 0.0

        # Project HIGH (upward from low_of_day)
        proj_high_ib = low_of_day + k * ib_floor + buffer
        proj_high_atr = low_of_day + atr_floor_mult * daily_atr
        ctx.projected_day_high_min = min(proj_high_ib, proj_high_atr)
        ctx.projected_day_high_max = max(proj_high_ib, proj_high_atr)

        # Project LOW (downward from high_of_day)
        proj_low_ib = high_of_day - k * ib_floor - buffer
        proj_low_atr = high_of_day - atr_floor_mult * daily_atr
        ctx.projected_day_low_min = min(proj_low_ib, proj_low_atr)
        ctx.projected_day_low_max = max(proj_low_ib, proj_low_atr)

    def _calculate_vwap_slope(self, ctx: SessionContext) -> None:
        """
        Calculate VWAP slope metrics.
        Updates ctx with slope, normalized slope, bias, and strength.
        """
        cfg = self.config.vwap_slope

        if len(self._vwap_history) < 3:
            ctx.vwap_slope = 0.0
            ctx.vwap_slope_normalized = 0.0
            ctx.vwap_slope_bias = "flat"
            ctx.vwap_slope_strength = 0.0
            ctx.vwap_accelerating = False
            ctx.vwap_decelerating = False
            return

        # Calculate slope using lookback window
        lookback = min(cfg.lookback_bars, len(self._vwap_history))
        vwaps = self._vwap_history[-lookback:]

        # Simple linear slope: (end - start) / (n - 1)
        raw_slope = (vwaps[-1] - vwaps[0]) / (len(vwaps) - 1)
        ctx.vwap_slope = raw_slope

        # Normalize by ATR for cross-symbol comparison
        if ctx.daily_atr > 1e-9:
            ctx.vwap_slope_normalized = raw_slope / ctx.daily_atr
        else:
            ctx.vwap_slope_normalized = 0.0

        # Classify slope bias
        norm = abs(ctx.vwap_slope_normalized)
        if ctx.vwap_slope_normalized > cfg.strong_slope_threshold:
            ctx.vwap_slope_bias = "strong_rising"
            ctx.vwap_slope_strength = min(100, (norm / cfg.strong_slope_threshold) * 70 + 30)
        elif ctx.vwap_slope_normalized > cfg.slope_threshold:
            ctx.vwap_slope_bias = "rising"
            ctx.vwap_slope_strength = (norm / cfg.strong_slope_threshold) * 70
        elif ctx.vwap_slope_normalized < -cfg.strong_slope_threshold:
            ctx.vwap_slope_bias = "strong_falling"
            ctx.vwap_slope_strength = min(100, (norm / cfg.strong_slope_threshold) * 70 + 30)
        elif ctx.vwap_slope_normalized < -cfg.slope_threshold:
            ctx.vwap_slope_bias = "falling"
            ctx.vwap_slope_strength = (norm / cfg.strong_slope_threshold) * 70
        else:
            ctx.vwap_slope_bias = "flat"
            ctx.vwap_slope_strength = 0.0

        # Track slope history for acceleration detection
        self._vwap_slope_history.append(ctx.vwap_slope_normalized)
        if len(self._vwap_slope_history) > cfg.acceleration_lookback + 2:
            self._vwap_slope_history.pop(0)

        # Acceleration / Deceleration detection
        if len(self._vwap_slope_history) >= cfg.acceleration_lookback:
            recent = self._vwap_slope_history[-cfg.acceleration_lookback:]

            # Accelerating: magnitude increasing consistently
            ctx.vwap_accelerating = all(
                abs(recent[i+1]) > abs(recent[i]) * 1.05  # 5% threshold
                for i in range(len(recent) - 1)
            )

            # Decelerating: magnitude decreasing consistently
            ctx.vwap_decelerating = all(
                abs(recent[i+1]) < abs(recent[i]) * 0.95  # 5% threshold
                for i in range(len(recent) - 1)
            )
        else:
            ctx.vwap_accelerating = False
            ctx.vwap_decelerating = False

        # Check trend alignment
        if ctx.directional_bias == "bullish" and ctx.vwap_slope_bias in ["rising", "strong_rising"]:
            ctx.vwap_trend_aligned = True
        elif ctx.directional_bias == "bearish" and ctx.vwap_slope_bias in ["falling", "strong_falling"]:
            ctx.vwap_trend_aligned = True
        else:
            ctx.vwap_trend_aligned = False

    def _apply_vwap_trade_filter(self, ctx: SessionContext) -> None:
        """
        Apply VWAP slope-based trade filtering.
        Sets supports_long, supports_short, and quality multipliers.
        """
        cfg = self.config.vwap_slope

        # Start with defaults
        ctx.vwap_supports_long = True
        ctx.vwap_supports_short = True
        ctx.vwap_quality_mult_long = 1.0
        ctx.vwap_quality_mult_short = 1.0

        # Early session: reduce VWAP slope influence
        is_early = ctx.minutes_since_open < cfg.early_session_minutes

        # =====================================================================
        # LONG FILTERING
        # =====================================================================
        if ctx.vwap_slope_bias in ["falling", "strong_falling"]:
            is_strong = ctx.vwap_slope_bias == "strong_falling"

            # Hard block: strong falling + accelerating
            if is_strong and ctx.vwap_accelerating and cfg.block_strong_counter:
                ctx.vwap_supports_long = False
                ctx.vwap_quality_mult_long = 0.0

            # Hard block: falling + price below + not extended
            elif cfg.block_counter_below_vwap and ctx.price_vs_vwap == "below":
                if ctx.distance_from_vwap_atr < 0.8 and ctx.vwap_slope_strength > 50:
                    ctx.vwap_supports_long = False
                    ctx.vwap_quality_mult_long = 0.0
                elif ctx.distance_from_vwap_atr >= 1.0:
                    # Extended - allow for reversal with penalty
                    ctx.vwap_quality_mult_long = cfg.decel_counter_allowance

            # Decelerating: allow with minor penalty
            elif ctx.vwap_decelerating:
                ctx.vwap_quality_mult_long = cfg.decel_counter_allowance

            # Strong falling: significant penalty
            elif is_strong:
                ctx.vwap_quality_mult_long = cfg.strong_counter_penalty

            # Moderate falling: standard penalty
            else:
                ctx.vwap_quality_mult_long = cfg.counter_quality_penalty

            # Early session: reduce penalty
            if is_early and ctx.vwap_supports_long:
                ctx.vwap_quality_mult_long = 1.0 - (1.0 - ctx.vwap_quality_mult_long) * cfg.early_session_weight

        # Rising VWAP: boost longs
        elif ctx.vwap_slope_bias in ["rising", "strong_rising"]:
            if ctx.price_vs_vwap == "above":
                ctx.vwap_quality_mult_long = cfg.aligned_quality_boost
            else:
                ctx.vwap_quality_mult_long = 1.0  # Neutral - price below rising VWAP

        # =====================================================================
        # SHORT FILTERING (mirror logic)
        # =====================================================================
        if ctx.vwap_slope_bias in ["rising", "strong_rising"]:
            is_strong = ctx.vwap_slope_bias == "strong_rising"

            # Hard block: strong rising + accelerating
            if is_strong and ctx.vwap_accelerating and cfg.block_strong_counter:
                ctx.vwap_supports_short = False
                ctx.vwap_quality_mult_short = 0.0

            # Hard block: rising + price above + not extended
            elif cfg.block_counter_below_vwap and ctx.price_vs_vwap == "above":
                if ctx.distance_from_vwap_atr < 0.8 and ctx.vwap_slope_strength > 50:
                    ctx.vwap_supports_short = False
                    ctx.vwap_quality_mult_short = 0.0
                elif ctx.distance_from_vwap_atr >= 1.0:
                    # Extended - allow for reversal with penalty
                    ctx.vwap_quality_mult_short = cfg.decel_counter_allowance

            # Decelerating: allow with minor penalty
            elif ctx.vwap_decelerating:
                ctx.vwap_quality_mult_short = cfg.decel_counter_allowance

            # Strong rising: significant penalty
            elif is_strong:
                ctx.vwap_quality_mult_short = cfg.strong_counter_penalty

            # Moderate rising: standard penalty
            else:
                ctx.vwap_quality_mult_short = cfg.counter_quality_penalty

            # Early session: reduce penalty
            if is_early and ctx.vwap_supports_short:
                ctx.vwap_quality_mult_short = 1.0 - (1.0 - ctx.vwap_quality_mult_short) * cfg.early_session_weight

        # Falling VWAP: boost shorts
        elif ctx.vwap_slope_bias in ["falling", "strong_falling"]:
            if ctx.price_vs_vwap == "below":
                ctx.vwap_quality_mult_short = cfg.aligned_quality_boost
            else:
                ctx.vwap_quality_mult_short = 1.0  # Neutral

        # After VWAP filter, apply combined structural filter
        self._apply_combined_structure_filter(ctx)

    def _calculate_ib_open_zone(self, ctx: SessionContext, candle,
                                 ema39: float, ema39_upper: float,
                                 ema39_lower: float,
                                 prior_high: float, prior_low: float) -> None:
        """
        Calculate IB open zone relative to EMA39 bands.
        Called on first bar only.

        Args:
            ctx: Session context to update
            candle: First candle of the session
            ema39: EMA39 value at open
            ema39_upper: Upper band (calculated if not provided)
            ema39_lower: Lower band (calculated if not provided)
            prior_high: Prior day high for gap analysis
            prior_low: Prior day low for gap analysis
        """
        cfg = self.config.ib_open_zone
        open_price = float(candle.open)

        # Store values
        ctx.ib_open_price = open_price
        ctx.ib_open_ema39 = ema39

        # Calculate bands if not provided
        if ema39_upper is None:
            ema39_upper = ema39 + (ctx.daily_atr * cfg.ema_band_multiplier)
        if ema39_lower is None:
            ema39_lower = ema39 - (ctx.daily_atr * cfg.ema_band_multiplier)

        ctx.ib_open_upper_band = ema39_upper
        ctx.ib_open_lower_band = ema39_lower

        # Calculate distance to EMA (in ATR)
        if ctx.daily_atr > 1e-9:
            ctx.ib_open_distance_to_ema = (open_price - ema39) / ctx.daily_atr
        else:
            ctx.ib_open_distance_to_ema = 0.0

        # Gap analysis
        if ctx.prior_close > 0 and ctx.daily_atr > 1e-9:
            gap = (open_price - ctx.prior_close) / ctx.daily_atr
            ctx.ib_open_gap_from_prior = gap
            ctx.ib_open_is_gap_up = gap > cfg.gap_threshold
            ctx.ib_open_is_gap_down = gap < -cfg.gap_threshold

            # True gap = outside prior day range
            if prior_high and prior_low:
                ctx.ib_open_is_true_gap = (open_price > prior_high) or (open_price < prior_low)

        # Classify zone
        at_ema_tolerance = ctx.daily_atr * cfg.at_ema_tolerance

        if open_price > ema39_upper:
            ctx.ib_open_zone = "above_upper"
            ctx.ib_open_zone_bias = "strong_bullish"
        elif open_price > ema39 + at_ema_tolerance:
            ctx.ib_open_zone = "upper_to_ema"
            ctx.ib_open_zone_bias = "bullish"
        elif open_price >= ema39 - at_ema_tolerance:
            ctx.ib_open_zone = "at_ema"
            ctx.ib_open_zone_bias = "neutral"
        elif open_price > ema39_lower:
            ctx.ib_open_zone = "ema_to_lower"
            ctx.ib_open_zone_bias = "bearish"
        else:
            ctx.ib_open_zone = "below_lower"
            ctx.ib_open_zone_bias = "strong_bearish"

        # Apply trade filtering based on zone
        self._apply_ib_open_zone_filter(ctx)

    def _apply_ib_open_zone_filter(self, ctx: SessionContext) -> None:
        """
        Apply trade filtering based on IB open zone.
        Sets ib_open_favors_long/short and quality multipliers.
        """
        cfg = self.config.ib_open_zone
        zone = ctx.ib_open_zone

        # Reset to defaults
        ctx.ib_open_favors_long = True
        ctx.ib_open_favors_short = True
        ctx.ib_open_quality_mult_long = 1.0
        ctx.ib_open_quality_mult_short = 1.0

        # =====================================================================
        # BELOW LOWER BAND - Bearish structure, favor shorts
        # =====================================================================
        if zone == "below_lower":
            # Penalize longs heavily
            if cfg.below_lower_block_longs:
                ctx.ib_open_favors_long = False
                ctx.ib_open_quality_mult_long = 0.0
            else:
                ctx.ib_open_quality_mult_long = cfg.below_lower_long_penalty

            # Boost shorts
            ctx.ib_open_quality_mult_short = cfg.below_lower_short_boost

            # Allow reversal longs if extended (gap down exhaustion)
            if cfg.allow_reversal_when_extended:
                if abs(ctx.ib_open_distance_to_ema) >= cfg.extended_reversal_threshold:
                    ctx.ib_open_favors_long = True
                    ctx.ib_open_quality_mult_long = max(0.85, cfg.below_lower_long_penalty)

        # =====================================================================
        # EMA TO LOWER BAND - Bearish zone, moderate short bias
        # =====================================================================
        elif zone == "ema_to_lower":
            ctx.ib_open_quality_mult_long = cfg.lower_zone_long_penalty
            ctx.ib_open_quality_mult_short = cfg.lower_zone_short_boost

        # =====================================================================
        # AT EMA - Neutral, no bias
        # =====================================================================
        elif zone == "at_ema":
            # No adjustment needed, defaults are fine
            pass

        # =====================================================================
        # UPPER BAND TO EMA - Bullish zone, moderate long bias
        # =====================================================================
        elif zone == "upper_to_ema":
            ctx.ib_open_quality_mult_long = cfg.upper_zone_long_boost
            ctx.ib_open_quality_mult_short = cfg.upper_zone_short_penalty

        # =====================================================================
        # ABOVE UPPER BAND - Bullish structure, favor longs
        # =====================================================================
        elif zone == "above_upper":
            # Penalize shorts heavily
            if cfg.above_upper_block_shorts:
                ctx.ib_open_favors_short = False
                ctx.ib_open_quality_mult_short = 0.0
            else:
                ctx.ib_open_quality_mult_short = cfg.above_upper_short_penalty

            # Boost longs
            ctx.ib_open_quality_mult_long = cfg.above_upper_long_boost

            # Allow reversal shorts if extended (gap up exhaustion)
            if cfg.allow_reversal_when_extended:
                if abs(ctx.ib_open_distance_to_ema) >= cfg.extended_reversal_threshold:
                    ctx.ib_open_favors_short = True
                    ctx.ib_open_quality_mult_short = max(0.85, cfg.above_upper_short_penalty)

    def _apply_combined_structure_filter(self, ctx: SessionContext) -> None:
        """
        Combine VWAP slope + IB open zone into unified structural filter.
        Both must allow the trade for structure_supports_* to be True.
        Quality multipliers are multiplicative.
        """
        # Combined support: both must allow
        ctx.structure_supports_long = ctx.vwap_supports_long and ctx.ib_open_favors_long
        ctx.structure_supports_short = ctx.vwap_supports_short and ctx.ib_open_favors_short

        # Combined quality: multiply (capped at reasonable bounds)
        ctx.structure_quality_mult_long = max(0.0, min(1.5,
            ctx.vwap_quality_mult_long * ctx.ib_open_quality_mult_long))
        ctx.structure_quality_mult_short = max(0.0, min(1.5,
            ctx.vwap_quality_mult_short * ctx.ib_open_quality_mult_short))

        # If one is blocking (0.0), the combined should also block
        if ctx.vwap_quality_mult_long == 0.0 or ctx.ib_open_quality_mult_long == 0.0:
            ctx.structure_supports_long = False
            ctx.structure_quality_mult_long = 0.0

        if ctx.vwap_quality_mult_short == 0.0 or ctx.ib_open_quality_mult_short == 0.0:
            ctx.structure_supports_short = False
            ctx.structure_quality_mult_short = 0.0

    def _compute_overlap_score(self, candles: List, idx: int, lookback: int) -> float:
        """
        Compute overlap score (0-1).
        Higher = more overlapping bars = range-bound/balanced.
        Lower = trending/directional.
        """
        start = max(0, idx - lookback + 1)
        window = candles[start:idx + 1]

        if len(window) < 2:
            return 0.0

        overlaps = []
        for i in range(1, len(window)):
            a = window[i - 1]
            b = window[i]

            a_range = max(float(a.high - a.low), 1e-9)

            overlap_low = max(float(a.low), float(b.low))
            overlap_high = min(float(a.high), float(b.high))
            overlap_amount = max(0.0, overlap_high - overlap_low)

            overlap_ratio = overlap_amount / a_range
            overlaps.append(overlap_ratio)

        return sum(overlaps) / len(overlaps) if overlaps else 0.0

    def _compute_trend_metrics(self, candles: List, idx: int, ctx: SessionContext) -> Tuple[float, str, float]:
        """
        Compute trend persistence and directional bias.

        Returns:
            (trend_persistence: 0-100, directional_bias: str, bias_strength: 0-100)
        """
        lookback = min(10, idx + 1)
        if lookback < 3:
            return 0.0, "neutral", 0.0

        window = candles[idx - lookback + 1:idx + 1]

        bull_bars = sum(1 for c in window if c.close > c.open)
        bear_bars = sum(1 for c in window if c.close < c.open)
        total = len(window)

        closes = [c.close for c in window]
        net_up = sum(1 for i in range(1, len(closes)) if closes[i] > closes[i-1])

        max_dir = max(bull_bars, bear_bars)
        persistence = (max_dir / total) * 100 if total > 0 else 0

        if ctx.impulse_count > 0:
            impulse_imbalance = abs(ctx.bull_impulse_count - ctx.bear_impulse_count) / ctx.impulse_count
            persistence = persistence * 0.7 + (impulse_imbalance * 100) * 0.3

        if ctx.rotation_count > 5:
            persistence *= 0.8

        if bull_bars > bear_bars + 2 or ctx.bull_impulse_count > ctx.bear_impulse_count + 1:
            bias = "bullish"
            strength = ((bull_bars - bear_bars) / total) * 100
        elif bear_bars > bull_bars + 2 or ctx.bear_impulse_count > ctx.bull_impulse_count + 1:
            bias = "bearish"
            strength = ((bear_bars - bull_bars) / total) * 100
        else:
            bias = "neutral"
            strength = 0.0

        return min(100, persistence), bias, min(100, abs(strength))

    def _update_breakout_state(self, ctx: SessionContext, candles: List, idx: int) -> None:
        """Track breakout status from IB or significant levels"""
        if not ctx.ib_complete:
            return

        c = candles[idx]

        if not ctx.breakout_active:
            if c.close > ctx.ib_high and c.close > c.open:
                ctx.breakout_active = True
                ctx.breakout_direction = "up"
                ctx.breakout_bar_idx = idx
                ctx.breakout_level = ctx.ib_high
            elif c.close < ctx.ib_low and c.close < c.open:
                ctx.breakout_active = True
                ctx.breakout_direction = "down"
                ctx.breakout_bar_idx = idx
                ctx.breakout_level = ctx.ib_low
        else:
            bars_since_breakout = idx - ctx.breakout_bar_idx

            # Failed breakout = price closes beyond IB MIDPOINT (not just back inside IB)
            # This is a stricter definition - breakout truly fails when price rejects
            # all the way back to the middle of the range
            if ctx.breakout_direction == "up":
                if c.close < ctx.ib_mid and bars_since_breakout >= self.config.failed_breakout_bars:
                    ctx.breakout_active = False
                    ctx.breakout_direction = "none"
                    ctx.failed_breakouts_up += 1
            elif ctx.breakout_direction == "down":
                if c.close > ctx.ib_mid and bars_since_breakout >= self.config.failed_breakout_bars:
                    ctx.breakout_active = False
                    ctx.breakout_direction = "none"
                    ctx.failed_breakouts_down += 1

    """
    FIXED _classify_phase method for SessionContextBuilder

    This fix adds proper handling for when price is INSIDE the IB range after IB completes.
    Previously, this case fell through to TRANSITION/WAIT, blocking all trades.

    Replace the existing _classify_phase method in session_context.py with this version.
    """

    def _classify_phase(self, ctx: SessionContext, candles: List, idx: int) -> Tuple[
        SessionPhase, float, PhaseTradeStyle, str]:
        """
        Classify the current session phase with VWAP slope awareness.

        FIXED: Added proper handling for "Inside IB" after IB completes.

        Returns:
            (phase, confidence, recommended_style, notes)
        """
        confidence = 70.0
        notes = ""

        # Get current price for position calculations
        current_close = candles[idx].close if idx < len(candles) else 0

        # =====================================================================
        # PHASE 1: INITIAL_BALANCE (IB forming)
        # =====================================================================
        if not ctx.ib_complete:
            return (SessionPhase.INITIAL_BALANCE, 95.0, PhaseTradeStyle.WAIT,
                    f"IB forming ({ctx.minutes_since_open}/{self.config.ib_period_minutes} min)")

        # =====================================================================
        # PHASE 2: EARLY_SESSION
        # =====================================================================
        is_early_session = ctx.minutes_since_open <= self.config.early_session_minutes

        if is_early_session and self.config.orb_mode:
            if ctx.breakout_active:
                bars_since_breakout = idx - ctx.breakout_bar_idx
                if bars_since_breakout <= self.config.breakout_hold_bars:
                    vwap_note = f" | VWAP {ctx.vwap_slope_bias}" if ctx.vwap_slope_bias != "flat" else ""
                    return (SessionPhase.BREAKOUT, 80.0, PhaseTradeStyle.AGGRESSIVE_BREAKOUT,
                            f"Early breakout {ctx.breakout_direction} from OR @ {ctx.breakout_level:.2f}{vwap_note}")

            if ctx.current_ib_extension != "none":
                return (SessionPhase.EARLY_SESSION, 75.0, PhaseTradeStyle.PULLBACK_CONTINUATION,
                        f"Early session, OR extension {ctx.current_ib_extension}")

            return (SessionPhase.EARLY_SESSION, 70.0, PhaseTradeStyle.WAIT,
                    f"Early session ({ctx.minutes_since_open} min), watching for OR breakout")

        is_late = ctx.minutes_to_close <= self.config.late_session_minutes

        # =====================================================================
        # EXHAUSTION CHECK
        # =====================================================================
        if ctx.range_spent_pct >= self.config.extended_atr_threshold * 100:
            if is_late:
                return (SessionPhase.LATE_EXHAUSTION, 85.0, PhaseTradeStyle.REVERSION,
                        f"Extended {ctx.range_spent_pct:.0f}% ATR + late session")
            else:
                return (SessionPhase.MEAN_REVERT, 75.0, PhaseTradeStyle.REVERSION,
                        f"Extended {ctx.range_spent_pct:.0f}% of daily ATR")

        # =====================================================================
        # FAILED BREAKOUT
        # =====================================================================
        total_failed = ctx.failed_breakouts_up + ctx.failed_breakouts_down
        if total_failed > 0:
            bars_since_breakout = idx - ctx.breakout_bar_idx if ctx.breakout_bar_idx >= 0 else 999
            if bars_since_breakout < 5:
                return (SessionPhase.FAILED_BREAKOUT, 80.0, PhaseTradeStyle.FADE_EXTREMES,
                        f"Failed breakout(s): up={ctx.failed_breakouts_up} down={ctx.failed_breakouts_down}")

        # =====================================================================
        # ACTIVE BREAKOUT / IB EXTENSION (price OUTSIDE IB)
        # =====================================================================
        if ctx.breakout_active:
            bars_since_breakout = idx - ctx.breakout_bar_idx

            # Check VWAP alignment for confidence adjustment
            vwap_aligned = (
                    (ctx.breakout_direction == "up" and ctx.vwap_slope_bias in ["rising", "strong_rising"]) or
                    (ctx.breakout_direction == "down" and ctx.vwap_slope_bias in ["falling", "strong_falling"])
            )

            if bars_since_breakout <= self.config.breakout_hold_bars:
                conf = 85.0 if vwap_aligned else 75.0
                vwap_note = " + VWAP confirms" if vwap_aligned else ""
                return (SessionPhase.BREAKOUT, conf, PhaseTradeStyle.AGGRESSIVE_BREAKOUT,
                        f"Active breakout {ctx.breakout_direction} from {ctx.breakout_level:.2f}{vwap_note}")
            else:
                conf = 80.0 if vwap_aligned else 70.0
                return (SessionPhase.IB_EXTENSION, conf, PhaseTradeStyle.PULLBACK_CONTINUATION,
                        f"IB extension {ctx.current_ib_extension}, look for pullbacks")

        if ctx.current_ib_extension != "none" and not ctx.breakout_active:
            return (SessionPhase.IB_EXTENSION, 70.0, PhaseTradeStyle.PULLBACK_CONTINUATION,
                    f"Extended {ctx.current_ib_extension} IB, {ctx.ib_extensions_up + ctx.ib_extensions_down} extensions today")

        # =====================================================================
        # NEW: INSIDE IB RANGE HANDLING (price INSIDE IB after IB completes)
        # =====================================================================
        # This is the FIX - previously this case fell through to TRANSITION/WAIT
        if ctx.ib_complete and ctx.current_ib_extension == "none":
            ib_range = ctx.ib_high - ctx.ib_low

            if ib_range > 1e-9:  # Valid IB range
                # Calculate position within IB (0 = at low, 1 = at high)
                pos_in_ib = (current_close - ctx.ib_low) / ib_range

                # Define edge zones (within 10% of edges)
                edge_threshold = 0.10
                near_ib_low = pos_in_ib <= edge_threshold
                near_ib_high = pos_in_ib >= (1.0 - edge_threshold)
                in_ib_middle = not near_ib_low and not near_ib_high

                # Check VWAP alignment for direction preference
                vwap_favors_long = ctx.vwap_slope_bias in ["rising", "strong_rising"]
                vwap_favors_short = ctx.vwap_slope_bias in ["falling", "strong_falling"]

                if near_ib_low:
                    # Near IB low - good spot for long entries (fade/reversal)
                    conf = 75.0 if vwap_favors_long else 65.0
                    vwap_note = " + VWAP rising" if vwap_favors_long else ""
                    return (SessionPhase.BALANCE, conf, PhaseTradeStyle.FADE_EXTREMES,
                            f"Inside IB near low ({pos_in_ib:.0%}) - long setup zone{vwap_note}")

                elif near_ib_high:
                    # Near IB high - good spot for short entries (fade/reversal)
                    conf = 75.0 if vwap_favors_short else 65.0
                    vwap_note = " + VWAP falling" if vwap_favors_short else ""
                    return (SessionPhase.BALANCE, conf, PhaseTradeStyle.FADE_EXTREMES,
                            f"Inside IB near high ({pos_in_ib:.0%}) - short setup zone{vwap_note}")

                elif in_ib_middle:
                    # Middle of IB - less favorable, but don't block completely
                    # Check if there's a clear directional bias
                    if ctx.directional_bias == "bullish" and vwap_favors_long:
                        return (SessionPhase.BALANCE, 60.0, PhaseTradeStyle.PULLBACK_CONTINUATION,
                                f"Inside IB middle ({pos_in_ib:.0%}) - bullish bias, wait for pullback to low")
                    elif ctx.directional_bias == "bearish" and vwap_favors_short:
                        return (SessionPhase.BALANCE, 60.0, PhaseTradeStyle.PULLBACK_CONTINUATION,
                                f"Inside IB middle ({pos_in_ib:.0%}) - bearish bias, wait for pullback to high")
                    else:
                        # True middle with no clear bias - be cautious but allow quality setups
                        return (SessionPhase.BALANCE, 55.0, PhaseTradeStyle.FADE_EXTREMES,
                                f"Inside IB middle ({pos_in_ib:.0%}) - range bound, prefer edge entries")

        # =====================================================================
        # TREND vs BALANCE vs ROTATION (with VWAP slope integration)
        # =====================================================================
        is_trending = (
                ctx.trend_persistence >= self.config.trend_persistence_threshold and
                ctx.impulse_count >= self.config.trend_impulse_min and
                ctx.balance_score < self.config.balance_threshold
        )

        is_strong_trend = (
                is_trending and
                ctx.strong_impulse_count >= 2 and
                ctx.rotation_count <= 3 and
                abs(ctx.bull_impulse_count - ctx.bear_impulse_count) >= 2
        )

        # VWAP slope can boost trend confidence
        if is_trending and ctx.vwap_trend_aligned:
            confidence += 10

        is_choppy = (
                ctx.rotation_count >= self.config.chop_rotation_threshold and
                ctx.balance_score >= 0.4
        )

        is_balanced = (
                ctx.balance_score >= self.config.balance_threshold and
                ctx.impulse_count <= 2 and
                ctx.rotation_count <= 3
        )

        # Late session modifications
        if is_late:
            if is_strong_trend:
                vwap_note = f" | VWAP {ctx.vwap_slope_bias}" if ctx.vwap_trend_aligned else ""
                return (SessionPhase.LATE_TREND, 80.0, PhaseTradeStyle.PULLBACK_CONTINUATION,
                        f"Strong trend into close, persistence={ctx.trend_persistence:.0f}{vwap_note}")
            elif ctx.range_spent_pct >= self.config.exhaustion_atr_threshold * 100:
                return (SessionPhase.LATE_EXHAUSTION, 75.0, PhaseTradeStyle.FADE_EXTREMES,
                        f"Late session + {ctx.range_spent_pct:.0f}% range spent")
            else:
                return (SessionPhase.LATE_SESSION, 70.0, PhaseTradeStyle.FADE_EXTREMES,
                        f"Late session, {ctx.minutes_to_close} mins to close")

        # Primary phase classification
        if is_strong_trend:
            vwap_note = " + VWAP aligned" if ctx.vwap_trend_aligned else ""
            conf = 90.0 if ctx.vwap_trend_aligned else 85.0
            return (SessionPhase.STRONG_TREND, conf, PhaseTradeStyle.PULLBACK_CONTINUATION,
                    f"Strong {ctx.directional_bias} trend, {ctx.impulse_count} impulses{vwap_note}")

        if is_trending:
            # Check for VWAP divergence warning
            vwap_diverging = (
                    (ctx.directional_bias == "bullish" and ctx.vwap_slope_bias in ["falling", "strong_falling"]) or
                    (ctx.directional_bias == "bearish" and ctx.vwap_slope_bias in ["rising", "strong_rising"])
            )
            if vwap_diverging:
                notes = f"{ctx.directional_bias.title()} trend but VWAP diverging - caution"
                conf = 65.0
            else:
                notes = f"{ctx.directional_bias.title()} trend, persistence={ctx.trend_persistence:.0f}"
                conf = 75.0 if ctx.vwap_trend_aligned else 70.0

            return (SessionPhase.TREND, conf, PhaseTradeStyle.PULLBACK_CONTINUATION, notes)

        if is_choppy:
            return (SessionPhase.ROTATION, 70.0, PhaseTradeStyle.AVOID,
                    f"Choppy, {ctx.rotation_count} rotations, balance={ctx.balance_score:.2f}")

        if is_balanced:
            return (SessionPhase.BALANCE, 75.0, PhaseTradeStyle.FADE_EXTREMES,
                    f"Balanced range, score={ctx.balance_score:.2f}")

        # =====================================================================
        # TRANSITION - Only reach here if nothing else matched
        # =====================================================================
        return (SessionPhase.TRANSITION, 50.0, PhaseTradeStyle.WAIT,
                "Transitional - wait for clarity")


# =============================================================================
# PHASE-AWARE SIGNAL ADJUSTMENTS (Enhanced with VWAP)
# =============================================================================

@dataclass
class PhaseAdjustment:
    """Adjustments to trading signals based on session phase and VWAP"""
    quality_multiplier: float = 1.0         # Multiply setup quality by this
    require_confirmation: bool = False       # Require extra confirmation
    prefer_direction: str = "none"           # "long" | "short" | "none"
    avoid_direction: str = "none"            # "long" | "short" | "none"
    stop_multiplier: float = 1.0            # Adjust stop distance
    entry_aggressiveness: str = "normal"    # "aggressive" | "normal" | "conservative"
    max_position_size: float = 1.0          # Position size multiplier
    vwap_adjusted: bool = False             # Was adjustment modified by VWAP?
    notes: str = ""


def get_phase_adjustment(ctx: SessionContext) -> PhaseAdjustment:
    """
    Get trading adjustments based on current session phase and VWAP slope.
    """
    phase = ctx.phase

    # IB forming - NO TRADE
    if phase == SessionPhase.INITIAL_BALANCE:
        return PhaseAdjustment(
            quality_multiplier=0.0,
            require_confirmation=True,
            entry_aggressiveness="conservative",
            max_position_size=0.0,
            notes="IB forming - NO TRADE, wait for range to set"
        )

    # Early session - cautious, reduced size
    if phase == SessionPhase.EARLY_SESSION:
        return PhaseAdjustment(
            quality_multiplier=0.8,
            require_confirmation=True,
            entry_aggressiveness="conservative",
            max_position_size=0.5,
            notes="Early session - reduced size, require confirmation"
        )

    # Opening (legacy/standard mode)
    if phase == SessionPhase.OPENING:
        return PhaseAdjustment(
            quality_multiplier=0.5,
            require_confirmation=True,
            entry_aggressiveness="conservative",
            max_position_size=0.5,
            notes="Opening volatility - reduce size, require confirmation"
        )

    # Strong trend - trade with trend
    if phase == SessionPhase.STRONG_TREND:
        prefer = "long" if ctx.directional_bias == "bullish" else "short" if ctx.directional_bias == "bearish" else "none"
        avoid = "short" if prefer == "long" else "long" if prefer == "short" else "none"

        # VWAP alignment boost
        quality_mult = 1.3 if ctx.vwap_trend_aligned else 1.2

        return PhaseAdjustment(
            quality_multiplier=quality_mult,
            prefer_direction=prefer,
            avoid_direction=avoid,
            entry_aggressiveness="aggressive",
            max_position_size=1.2,
            vwap_adjusted=ctx.vwap_trend_aligned,
            notes=f"Strong {ctx.directional_bias} trend" + (" + VWAP confirms" if ctx.vwap_trend_aligned else "")
        )

    # Trend
    if phase == SessionPhase.TREND:
        prefer = "long" if ctx.directional_bias == "bullish" else "short" if ctx.directional_bias == "bearish" else "none"

        # Check for VWAP divergence
        vwap_diverging = (
            (ctx.directional_bias == "bullish" and ctx.vwap_slope_bias in ["falling", "strong_falling"]) or
            (ctx.directional_bias == "bearish" and ctx.vwap_slope_bias in ["rising", "strong_rising"])
        )

        if vwap_diverging:
            return PhaseAdjustment(
                quality_multiplier=0.9,
                prefer_direction=prefer,
                require_confirmation=True,
                entry_aggressiveness="conservative",
                vwap_adjusted=True,
                notes=f"{ctx.directional_bias.title()} trend but VWAP diverging - require confirmation"
            )

        quality_mult = 1.15 if ctx.vwap_trend_aligned else 1.1
        return PhaseAdjustment(
            quality_multiplier=quality_mult,
            prefer_direction=prefer,
            entry_aggressiveness="normal",
            vwap_adjusted=ctx.vwap_trend_aligned,
            notes=f"{ctx.directional_bias.title()} trend" + (" + VWAP aligned" if ctx.vwap_trend_aligned else "")
        )

    # IB Extension / Breakout
    if phase in [SessionPhase.IB_EXTENSION, SessionPhase.BREAKOUT]:
        prefer = "long" if ctx.current_ib_extension == "above" or ctx.breakout_direction == "up" else "short"

        # Check VWAP alignment with breakout direction
        vwap_confirms = (
            (prefer == "long" and ctx.vwap_slope_bias in ["rising", "strong_rising"]) or
            (prefer == "short" and ctx.vwap_slope_bias in ["falling", "strong_falling"])
        )

        quality_mult = 1.25 if vwap_confirms else 1.1

        return PhaseAdjustment(
            quality_multiplier=quality_mult,
            prefer_direction=prefer,
            entry_aggressiveness="aggressive" if phase == SessionPhase.BREAKOUT else "normal",
            max_position_size=1.15 if vwap_confirms else 1.0,
            vwap_adjusted=vwap_confirms,
            notes=f"IB extension {ctx.current_ib_extension or ctx.breakout_direction}" +
                  (" + VWAP confirms" if vwap_confirms else "")
        )

    # Balance - fade edges
    if phase == SessionPhase.BALANCE:
        return PhaseAdjustment(
            quality_multiplier=1.0,
            entry_aggressiveness="conservative",
            stop_multiplier=0.8,
            notes="Balanced range - fade extremes, tight stops"
        )

    # Rotation / Chop - avoid or reduce
    if phase == SessionPhase.ROTATION:
        return PhaseAdjustment(
            quality_multiplier=0.6,
            require_confirmation=True,
            entry_aggressiveness="conservative",
            max_position_size=0.5,
            notes="Choppy rotation - reduce activity"
        )

    # Failed breakout - fade
    if phase == SessionPhase.FAILED_BREAKOUT:
        avoid = "long" if ctx.failed_breakouts_up > ctx.failed_breakouts_down else "short"
        prefer = "short" if avoid == "long" else "long"
        return PhaseAdjustment(
            quality_multiplier=1.1,
            prefer_direction=prefer,
            avoid_direction=avoid,
            entry_aggressiveness="normal",
            notes=f"Failed breakout - favor {prefer} reversion"
        )

    # Mean revert / Exhaustion
    if phase in [SessionPhase.MEAN_REVERT, SessionPhase.LATE_EXHAUSTION]:
        if ctx.hod_idx > ctx.lod_idx:
            prefer = "short"
            avoid = "long"
        else:
            prefer = "long"
            avoid = "short"

        # Check if VWAP decelerating (supports reversion)
        vwap_supports_reversion = ctx.vwap_decelerating
        quality_mult = 1.25 if vwap_supports_reversion else 1.1

        return PhaseAdjustment(
            quality_multiplier=quality_mult,
            prefer_direction=prefer,
            avoid_direction=avoid,
            entry_aggressiveness="conservative",
            vwap_adjusted=vwap_supports_reversion,
            notes=f"Extended - favor {prefer} reversion" +
                  (" + VWAP decelerating" if vwap_supports_reversion else "")
        )

    # Late session
    if phase == SessionPhase.LATE_SESSION:
        return PhaseAdjustment(
            quality_multiplier=0.9,
            require_confirmation=True,
            entry_aggressiveness="conservative",
            max_position_size=0.7,
            notes="Late session - reduce activity, tighter management"
        )

    # Late trend
    if phase == SessionPhase.LATE_TREND:
        prefer = "long" if ctx.directional_bias == "bullish" else "short"
        quality_mult = 1.1 if ctx.vwap_trend_aligned else 1.0

        return PhaseAdjustment(
            quality_multiplier=quality_mult,
            prefer_direction=prefer,
            entry_aggressiveness="conservative",
            max_position_size=0.8,
            vwap_adjusted=ctx.vwap_trend_aligned,
            notes=f"Late {ctx.directional_bias} trend" + (" + VWAP aligned" if ctx.vwap_trend_aligned else "")
        )

    # Default / Transition
    return PhaseAdjustment(
        quality_multiplier=0.8,
        require_confirmation=True,
        entry_aggressiveness="conservative",
        max_position_size=0.7,
        notes="Transitional - wait for clarity"
    )


# =============================================================================
# VWAP TRADE FILTER HELPER
# =============================================================================

@dataclass
class VWAPTradeFilter:
    """
    Result of VWAP slope-based trade filtering.
    Use this to check if a trade is allowed and get quality adjustments.
    """
    allows_trade: bool
    quality_multiplier: float
    reason: str
    vwap_slope_bias: str
    vwap_slope_strength: float
    price_vs_vwap: str

    def __str__(self) -> str:
        status = "✓" if self.allows_trade else "✗"
        return f"{status} VWAP {self.vwap_slope_bias}({self.vwap_slope_strength:.0f}%) | {self.reason} | x{self.quality_multiplier:.2f}"


def check_vwap_allows_trade(ctx: SessionContext, direction: str, setup_type: str = "continuation") -> VWAPTradeFilter:
    """
    Check if VWAP slope allows a trade in the given direction.

    Args:
        ctx: SessionContext with VWAP slope data
        direction: "long" or "short"
        setup_type: "continuation" | "reversal" | "breakout"

    Returns:
        VWAPTradeFilter with allow/block decision and quality adjustment
    """
    if direction == "long":
        allows = ctx.vwap_supports_long
        mult = ctx.vwap_quality_mult_long
    else:
        allows = ctx.vwap_supports_short
        mult = ctx.vwap_quality_mult_short

    # Build reason
    if allows:
        if mult >= 1.05:
            reason = f"VWAP {ctx.vwap_slope_bias} supports {direction}"
        elif mult >= 0.95:
            reason = f"VWAP neutral for {direction}"
        elif ctx.vwap_decelerating:
            reason = f"VWAP {ctx.vwap_slope_bias} but decelerating - allowed with penalty"
        else:
            reason = f"VWAP {ctx.vwap_slope_bias} - counter-trend penalty applied"
    else:
        reason = f"VWAP {ctx.vwap_slope_bias} blocks {direction}"

    # Reversal setups get more leeway
    if setup_type == "reversal" and not allows:
        if ctx.distance_from_vwap_atr >= 1.0:
            allows = True
            mult = 0.9
            reason = f"Reversal allowed - extended {ctx.distance_from_vwap_atr:.1f} ATR from VWAP"

    return VWAPTradeFilter(
        allows_trade=allows,
        quality_multiplier=mult,
        reason=reason,
        vwap_slope_bias=ctx.vwap_slope_bias,
        vwap_slope_strength=ctx.vwap_slope_strength,
        price_vs_vwap=ctx.price_vs_vwap
    )


# =============================================================================
# COMBINED STRUCTURE TRADE FILTER
# =============================================================================

@dataclass
class StructureTradeFilter:
    """
    Combined structural filter result (VWAP slope + IB open zone).
    Use this to check if a trade is structurally allowed.
    """
    allows_trade: bool
    quality_multiplier: float
    reason: str

    # Component details
    vwap_allows: bool
    vwap_quality: float
    vwap_reason: str

    ib_open_allows: bool
    ib_open_quality: float
    ib_open_zone: str

    def __str__(self) -> str:
        status = "✓" if self.allows_trade else "✗"
        return f"{status} STRUCTURE | {self.reason} | x{self.quality_multiplier:.2f}"

    def detailed_str(self) -> str:
        """Multi-line detailed breakdown"""
        lines = [
            f"{'✓' if self.allows_trade else '✗'} COMBINED: {self.reason} (x{self.quality_multiplier:.2f})",
            f"  VWAP:    {'✓' if self.vwap_allows else '✗'} {self.vwap_reason} (x{self.vwap_quality:.2f})",
            f"  IB Open: {'✓' if self.ib_open_allows else '✗'} zone={self.ib_open_zone} (x{self.ib_open_quality:.2f})",
        ]
        return "\n".join(lines)


def check_structure_allows_trade(ctx: SessionContext, direction: str,
                                  setup_type: str = "continuation") -> StructureTradeFilter:
    """
    Check if combined structure (VWAP slope + IB open zone) allows a trade.

    Args:
        ctx: SessionContext with VWAP and IB open zone data
        direction: "long" or "short"
        setup_type: "continuation" | "reversal" | "breakout"

    Returns:
        StructureTradeFilter with combined decision and quality adjustment
    """
    # Get component filters
    if direction == "long":
        vwap_allows = ctx.vwap_supports_long
        vwap_quality = ctx.vwap_quality_mult_long
        ib_allows = ctx.ib_open_favors_long
        ib_quality = ctx.ib_open_quality_mult_long
        combined_allows = ctx.structure_supports_long
        combined_quality = ctx.structure_quality_mult_long
    else:
        vwap_allows = ctx.vwap_supports_short
        vwap_quality = ctx.vwap_quality_mult_short
        ib_allows = ctx.ib_open_favors_short
        ib_quality = ctx.ib_open_quality_mult_short
        combined_allows = ctx.structure_supports_short
        combined_quality = ctx.structure_quality_mult_short

    # Build VWAP reason
    if vwap_allows:
        if vwap_quality >= 1.05:
            vwap_reason = f"VWAP {ctx.vwap_slope_bias} supports"
        elif vwap_quality >= 0.95:
            vwap_reason = "VWAP neutral"
        else:
            vwap_reason = f"VWAP {ctx.vwap_slope_bias} - penalty"
    else:
        vwap_reason = f"VWAP {ctx.vwap_slope_bias} blocks"

    # Build combined reason
    reasons = []
    if not vwap_allows:
        reasons.append(f"VWAP {ctx.vwap_slope_bias} blocks")
    if not ib_allows:
        reasons.append(f"IB open {ctx.ib_open_zone} blocks")

    if combined_allows:
        if combined_quality >= 1.1:
            reason = f"Structure supports {direction}"
        elif combined_quality >= 0.95:
            reason = f"Structure neutral for {direction}"
        else:
            reason = f"Structure allows {direction} with penalty"
    else:
        reason = " + ".join(reasons) if reasons else f"Structure blocks {direction}"

    # Reversal override for extended conditions
    if setup_type == "reversal" and not combined_allows:
        # Check if extended from both VWAP and IB open
        extended_from_vwap = ctx.distance_from_vwap_atr >= 1.0
        extended_from_ema = abs(ctx.ib_open_distance_to_ema) >= 1.0

        if extended_from_vwap or extended_from_ema:
            combined_allows = True
            combined_quality = 0.85
            reason = f"Reversal allowed - extended structure"

    return StructureTradeFilter(
        allows_trade=combined_allows,
        quality_multiplier=combined_quality,
        reason=reason,
        vwap_allows=vwap_allows,
        vwap_quality=vwap_quality,
        vwap_reason=vwap_reason,
        ib_open_allows=ib_allows,
        ib_open_quality=ib_quality,
        ib_open_zone=ctx.ib_open_zone
    )


# =============================================================================
# USAGE EXAMPLE
# =============================================================================

# if __name__ == "__main__":
    # from dataclasses import dataclass as dc
    #
    #
    # @dc
    # class MockCandle:
    #     timestamp: str
    #     open: float
    #     high: float
    #     low: float
    #     close: float
    #     range_vs_atr: float = 0.8
    #
    #
    # print("=" * 80)
    # print("SCENARIO 1: IB Opens BELOW Lower Band (Bearish Structure)")
    # print("=" * 80)
    #
    # # Scenario: Session opens below EMA39 lower band (gap down / weak open)
    # candles_bearish = [
    #     MockCandle("09:30", 95, 96, 94, 94.5, range_vs_atr=0.7),  # Opens at 95, below lower band
    #     MockCandle("09:45", 94.5, 95.5, 94, 95, range_vs_atr=0.5),
    #     MockCandle("10:00", 95, 95.5, 93, 93.5, range_vs_atr=0.8),
    #     MockCandle("10:15", 93.5, 94.5, 93, 94, range_vs_atr=0.5),
    # ]
    #
    # # EMA39 = 100, bands at 100 +/- 4.5 (1.5 * 3.0 ATR)
    # ema39 = 100.0
    # ema39_upper = 104.5
    # ema39_lower = 95.5  # Open at 95 is BELOW this!
    #
    # vwap_falling = [96.0, 95.5, 95.0, 94.5]  # Falling VWAP confirms bearish
    #
    # config = SessionConfig.orb_15min()
    # builder = SessionContextBuilder(config)
    #
    # ctx = builder.create(
    #     session_date="2025-01-15",
    #     prior_close=100.0,  # Gap down from 100 to 95
    #     daily_atr=3.0,
    #     bar_timeframe_minutes=15
    # )
    #
    # for i, c in enumerate(candles_bearish):
    #     ctx = builder.update(
    #         ctx, candles_bearish, i,
    #         ema39=ema39 if i == 0 else None,  # Only pass on bar 0
    #         ema39_upper=ema39_upper if i == 0 else None,
    #         ema39_lower=ema39_lower if i == 0 else None,
    #         prior_high=102.0 if i == 0 else None,
    #         prior_low=99.0 if i == 0 else None
    #     )
    #
    #     print(f"\nBar {i} ({c.timestamp}): O={c.open:.1f} C={c.close:.1f}")
    #
    #     if i == 0:
    #         print(f"  IB Open Zone: {ctx.ib_open_zone} (bias: {ctx.ib_open_zone_bias})")
    #         print(f"  Distance to EMA: {ctx.ib_open_distance_to_ema:.2f} ATR")
    #         print(f"  Gap: {ctx.ib_open_gap_from_prior:.2f} ATR (true gap: {ctx.ib_open_is_true_gap})")
    #
    #     print(f"  VWAP Slope: {ctx.vwap_slope_bias} ({ctx.vwap_slope_strength:.0f}%)")
    #
    #     # Check combined structure
    #     long_struct = check_structure_allows_trade(ctx, "long", "continuation")
    #     short_struct = check_structure_allows_trade(ctx, "short", "continuation")
    #
    #     print(f"\n  Long:  {long_struct}")
    #     print(f"  Short: {short_struct}")
    #
    # print("\n" + "=" * 80)
    # print("SCENARIO 2: IB Opens in Upper Zone (Bullish Structure)")
    # print("=" * 80)
    #
    # # Scenario: Session opens above EMA39 (strong open)
    # candles_bullish = [
    #     MockCandle("09:30", 103, 104, 102.5, 103.5, range_vs_atr=0.5),  # Opens at 103, upper zone
    #     MockCandle("09:45", 103.5, 105, 103, 104.5, range_vs_atr=0.7),
    #     MockCandle("10:00", 104.5, 106, 104, 105.5, range_vs_atr=0.7),
    # ]
    #
    # vwap_rising = [102.5, 103.0, 103.8]
    #
    # builder2 = SessionContextBuilder(config)
    # ctx2 = builder2.create(
    #     session_date="2025-01-15",
    #     prior_close=101.0,
    #     daily_atr=3.0,
    #     bar_timeframe_minutes=15
    # )
    #
    # for i, c in enumerate(candles_bullish):
    #     ctx2 = builder2.update(
    #         ctx2, candles_bullish, i,
    #         vwap=vwap_rising[i],
    #         ema39=100.0 if i == 0 else None,
    #         ema39_upper=104.5 if i == 0 else None,
    #         ema39_lower=95.5 if i == 0 else None
    #     )
    #
    #     print(f"\nBar {i} ({c.timestamp}): O={c.open:.1f} C={c.close:.1f}")
    #
    #     if i == 0:
    #         print(f"  IB Open Zone: {ctx2.ib_open_zone} (bias: {ctx2.ib_open_zone_bias})")
    #
    #     print(f"  VWAP Slope: {ctx2.vwap_slope_bias}")
    #
    #     long_struct = check_structure_allows_trade(ctx2, "long", "continuation")
    #     short_struct = check_structure_allows_trade(ctx2, "short", "continuation")
    #
    #     print(f"  Long:  {long_struct}")
    #     print(f"  Short: {short_struct}")
    #
    # print("\n" + "=" * 80)
    # print("SCENARIO 3: IB Opens BELOW Lower Band but EXTENDED (Reversal Opportunity)")
    # print("=" * 80)
    #
    # # Scenario: Big gap down, price extended - allow reversal longs
    # candles_extended = [
    #     MockCandle("09:30", 92, 93, 91, 92.5, range_vs_atr=0.7),  # Opens way below
    #     MockCandle("09:45", 92.5, 94, 92, 93.5, range_vs_atr=0.7),  # Bounce
    # ]
    #
    # vwap_ext = [93.0, 93.5]
    #
    # builder3 = SessionContextBuilder(config)
    # ctx3 = builder3.create(
    #     session_date="2025-01-15",
    #     prior_close=100.0,  # Big gap down
    #     daily_atr=3.0,
    #     bar_timeframe_minutes=15
    # )
    #
    # for i, c in enumerate(candles_extended):
    #     ctx3 = builder3.update(
    #         ctx3, candles_extended, i,
    #         vwap=vwap_ext[i],
    #         ema39=100.0 if i == 0 else None,  # EMA at 100, price at 92 = extended
    #     )
    #
    #     print(f"\nBar {i} ({c.timestamp}): O={c.open:.1f} C={c.close:.1f}")
    #
    #     if i == 0:
    #         print(f"  IB Open Zone: {ctx3.ib_open_zone}")
    #         print(f"  Distance to EMA: {ctx3.ib_open_distance_to_ema:.2f} ATR (EXTENDED!)")
    #
    #     # Test reversal vs continuation
    #     long_cont = check_structure_allows_trade(ctx3, "long", "continuation")
    #     long_rev = check_structure_allows_trade(ctx3, "long", "reversal")
    #
    #     print(f"  Long (continuation): {long_cont}")
    #     print(f"  Long (reversal):     {long_rev}")
    #
    # print("\n" + "=" * 80)
    # print("SUMMARY - IB Open Zone Trade Filtering")
    # print("=" * 80)
    # print("""
    # | IB Open Zone    | Long Quality | Short Quality | Notes                    |
    # |-----------------|--------------|---------------|--------------------------|
    # | above_upper     | x1.15 boost  | x0.70 penalty | Gap up - favor longs     |
    # | upper_to_ema    | x1.10 boost  | x0.85 penalty | Bullish zone             |
    # | at_ema          | x1.00        | x1.00         | Neutral                  |
    # | ema_to_lower    | x0.85 penalty| x1.10 boost   | Bearish zone             |
    # | below_lower     | x0.70 penalty| x1.15 boost   | Gap down - favor shorts  |
    #
    # Combined with VWAP slope for multiplicative effect:
    # - IB below_lower + VWAP falling = Long blocked, Short x1.27 (1.15 * 1.10)
    # - IB upper_to_ema + VWAP rising = Long x1.21 (1.10 * 1.10), Short penalized
    # """)
    # print("\n" + "=" * 80)
    # print("FULL SESSION LOG")
    # print("=" * 80)
    #
    # notes: List[str] = []
    # ctx.write_to(notes)
    # for line in notes:
    #     print(line)