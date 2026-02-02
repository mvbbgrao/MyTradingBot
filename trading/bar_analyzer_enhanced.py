"""
Enhanced Unified Bar Analyzer
Adds:
- Two-bar consecutive patterns (weak bull + hammer, etc.)
- Three-bar patterns (morning star, 1-2-3 reversal, etc.)
- Volume confirmations (rvol, vol_z, delta alignment)
- Order flow integration (flow_state, delta_confidence)

Optimized for Candle dataclass with pre-calculated fields:
- Geometry: range, body, body_frac, upper_wick, lower_wick, buying_pressure
- Volume: rvol_slot_20, vol_z, rvol property (with fallback)
- Order flow: delta_proxy, delta_confidence, flow_state (FlowState)
- Indicators: atr, vwap, ema39, range_vs_atr
- Properties: is_bull_bar, is_strong_bull_bar, is_bear_bar, is_strong_bear_bar
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, TYPE_CHECKING, Any

from services.candle_models import Candle, FlowState  # Adjust import path as needed

from enum import Enum


# =============================================================================
# ENUMS
# =============================================================================

class BarType(Enum):
    """What kind of bar is this?"""
    STRONG_BULL = "strong_bull"
    STRONG_BEAR = "strong_bear"
    BULL = "bull"
    BEAR = "bear"
    WEAK_BULL = "weak_bull"          # NEW: Bull with rejection (large upper wick)
    WEAK_BEAR = "weak_bear"          # NEW: Bear with rejection (large lower wick)
    DOJI = "doji"
    HAMMER = "hammer"
    SHOOTING_STAR = "shooting_star"
    INSIDE_BAR = "inside_bar"
    OUTSIDE_BAR = "outside_bar"
    ENGULFING_BULL = "engulfing_bull"
    ENGULFING_BEAR = "engulfing_bear"
    NARROW_RANGE = "narrow_range"
    WIDE_RANGE = "wide_range"
    NEUTRAL = "neutral"


class TwoBarPattern(Enum):
    """Two-bar consecutive patterns"""
    NONE = "none"
    # Bullish patterns
    WEAK_BULL_HAMMER = "weak_bull_hammer"           # Weak bull + hammer (bullish reversal)
    BEAR_HAMMER = "bear_hammer"                     # Bear bar + hammer (potential reversal)
    BULL_INSIDE_BULL = "bull_inside_bull"           # Inside bar breakout setup (bullish)
    FAILED_BREAKDOWN = "failed_breakdown"           # Bear bar followed by strong bull reclaim

    # Bearish patterns
    WEAK_BEAR_SHOOTINGSTAR = "weak_bear_shootingstar"  # Weak bear + shooting star (bearish reversal)
    BULL_SHOOTINGSTAR = "bull_shootingstar"            # Bull bar + shooting star (potential reversal)
    BEAR_INSIDE_BEAR = "bear_inside_bear"              # Inside bar breakout setup (bearish)
    FAILED_BREAKOUT = "failed_breakout"                # Bull bar followed by strong bear rejection

    # Continuation patterns
    BULL_BULL_CONTINUATION = "bull_bull_continuation"  # Two strong bulls
    BEAR_BEAR_CONTINUATION = "bear_bear_continuation"  # Two strong bears
    PULLBACK_REVERSAL_LONG = "pullback_reversal_long"  # Bear(s) then bull signal bar
    PULLBACK_REVERSAL_SHORT = "pullback_reversal_short"  # Bull(s) then bear signal bar


class ThreeBarPattern(Enum):
    """Three-bar consecutive patterns"""
    NONE = "none"

    # =========================================================================
    # REVERSAL PATTERNS
    # =========================================================================

    # Morning/Evening Star (classic candlestick)
    MORNING_STAR = "morning_star"               # Bear → Small/Doji → Bull (bullish reversal)
    EVENING_STAR = "evening_star"               # Bull → Small/Doji → Bear (bearish reversal)

    # Three Inside (harami confirmation)
    THREE_INSIDE_UP = "three_inside_up"         # Bear → Inside Bull → Bull closes above bar 1 high
    THREE_INSIDE_DOWN = "three_inside_down"     # Bull → Inside Bear → Bear closes below bar 1 low

    # Three Outside (engulfing confirmation)
    THREE_OUTSIDE_UP = "three_outside_up"       # Bear → Bull Engulf → Bull continuation
    THREE_OUTSIDE_DOWN = "three_outside_down"   # Bull → Bear Engulf → Bear continuation

    # 1-2-3 Reversal (structural)
    ONE_TWO_THREE_LONG = "123_reversal_long"    # Lower Low → Higher Low → Break above bar 2 high
    ONE_TWO_THREE_SHORT = "123_reversal_short"  # Higher High → Lower High → Break below bar 2 low

    # =========================================================================
    # CONTINUATION PATTERNS
    # =========================================================================

    # Three Soldiers/Crows (strong continuation)
    THREE_WHITE_SOLDIERS = "three_white_soldiers"  # Bull → Bull → Bull (each higher close)
    THREE_BLACK_CROWS = "three_black_crows"        # Bear → Bear → Bear (each lower close)

    # Impulse-Pullback-Signal (core setup formalized)
    IMPULSE_PULLBACK_LONG = "impulse_pullback_long"   # Bull impulse → Pullback bar(s) → Bull signal
    IMPULSE_PULLBACK_SHORT = "impulse_pullback_short" # Bear impulse → Pullback bar(s) → Bear signal

    # =========================================================================
    # SQUEEZE/TRAP PATTERNS
    # =========================================================================

    # Squeeze Breakout (inside bars then directional)
    SQUEEZE_BREAKOUT_LONG = "squeeze_breakout_long"   # Narrow → Narrow → Bull breakout
    SQUEEZE_BREAKOUT_SHORT = "squeeze_breakout_short" # Narrow → Narrow → Bear breakout

    # Failed Pattern (trap)
    BULL_TRAP = "bull_trap"                     # Bull → Bull → Strong Bear (fails to follow through)
    BEAR_TRAP = "bear_trap"                     # Bear → Bear → Strong Bull (fails to follow through)


class TrendState(Enum):
    """What is the trend doing?"""
    STRONG_UP = "strong_up"
    UP = "up"
    PULLBACK_IN_UP = "pullback_in_up"
    STRONG_DOWN = "strong_down"
    DOWN = "down"
    PULLBACK_IN_DOWN = "pullback_in_down"
    RANGE = "range"
    CHOP = "chop"


class SetupType(Enum):
    """What setup is forming/present?"""
    NONE = "none"
    PULLBACK_LONG = "pullback_long"
    PULLBACK_SHORT = "pullback_short"
    BREAKOUT_LONG = "breakout_long"
    BREAKOUT_SHORT = "breakout_short"
    REVERSAL_LONG = "reversal_long"
    REVERSAL_SHORT = "reversal_short"
    CONTINUATION_LONG = "continuation_long"      # Trend continuation (NOT reversal)
    CONTINUATION_SHORT = "continuation_short"    # Trend continuation (NOT reversal)
    INSIDE_BAR_LONG = "inside_bar_long"
    INSIDE_BAR_SHORT = "inside_bar_short"
    TWO_BAR_REVERSAL_LONG = "two_bar_reversal_long"
    TWO_BAR_REVERSAL_SHORT = "two_bar_reversal_short"


class EntrySignal(Enum):
    """What should we do?"""
    ENTER_LONG = "enter_long"
    ENTER_SHORT = "enter_short"
    WAIT_LONG = "wait_long"
    WAIT_SHORT = "wait_short"
    NO_TRADE = "no_trade"


class VolumeConfirmation(Enum):
    """Volume confirmation state"""
    STRONG_CONFIRM = "strong_confirm"      # High volume supports direction
    CONFIRM = "confirm"                     # Normal volume, direction aligned
    NEUTRAL = "neutral"                     # No clear signal
    DIVERGENCE = "divergence"               # Volume diverges from price
    STRONG_DIVERGENCE = "strong_divergence" # High volume against direction


class SignalStrength(Enum):
    """Signal strength classification for position sizing and entry timing"""
    STRONG = "STRONG"      # Enter now, full size
    MODERATE = "MODERATE"  # Enter now, reduced size
    WEAK = "WEAK"          # Wait for trigger
    NONE = "NONE"          # No trade


class ConsolidationState(Enum):
    """Consolidation/Squeeze state"""
    NONE = "none"
    FORMING = "forming"
    ESTABLISHED = "established"
    SQUEEZE = "squeeze"
    BREAKOUT_PENDING = "breakout_pending"
    BREAKING_UP = "breaking_up"
    BREAKING_DOWN = "breaking_down"


# =============================================================================
# NEW: VOLUME ANALYSIS DATACLASS
# =============================================================================

@dataclass
class VolumeAnalysis:
    """Volume and order flow confirmation analysis"""
    confirmation: VolumeConfirmation

    # Raw metrics
    rvol: float                    # Relative volume (1.0 = normal)
    vol_z: float                   # Volume z-score
    delta_direction: str           # "bull" | "bear" | "neutral"
    delta_confidence: float        # 0-100


    # Derived
    volume_expanding: bool         # Volume increasing
    delta_aligned: bool            # Delta aligns with price direction

    # Quality score
    confirmation_score: float      # 0-100, higher = stronger confirmation

    def __str__(self) -> str:
        emoji = {
            VolumeConfirmation.STRONG_CONFIRM: "🟢🟢",
            VolumeConfirmation.CONFIRM: "🟢",
            VolumeConfirmation.NEUTRAL: "⚪",
            VolumeConfirmation.DIVERGENCE: "🟡",
            VolumeConfirmation.STRONG_DIVERGENCE: "🔴",
        }.get(self.confirmation, "")

        return (f"{emoji} {self.confirmation.value} | "
                f"RVOL:{self.rvol:.1f} Vol-Z:{self.vol_z:.1f} | "
                f"Delta:{self.delta_direction}({self.delta_confidence:.0f}%) | "
                f"Score:{self.confirmation_score:.0f}")

    def write_to(self, notes: List[str], prefix: str = "") -> None:
        """Write log-friendly volume analysis to notes list"""
        p = f"{prefix}[VOL] " if prefix else "[VOL] "

        notes.append(f"{p}confirmation={self.confirmation.value} score={self.confirmation_score:.1f}")
        notes.append(f"{p}rvol={self.rvol:.2f} vol_z={self.vol_z:.2f} expanding={self.volume_expanding}")
        notes.append(f"{p}delta_dir={self.delta_direction} delta_conf={self.delta_confidence:.1f} aligned={self.delta_aligned}")
    def to_dict(self) -> dict:
        return {
            "confirmation": self.confirmation.value,
            "rvol": self.rvol,
            "vol_z": self.vol_z,
            "delta_direction": self.delta_direction,
            "delta_confidence": self.delta_confidence,
            "volume_expanding": self.volume_expanding,
            "delta_aligned": self.delta_aligned,
            "confirmation_score": self.confirmation_score,
        }


# =============================================================================
# NEW: IMPULSE ANALYSIS DATACLASS
# =============================================================================

@dataclass
class ImpulseAnalysis:
    """Impulse bar analysis - measures conviction/strength"""
    is_impulse: bool               # Range >= ATR threshold
    is_strong_impulse: bool        # Range >= strong threshold (1.3x ATR)

    # Metrics
    range_vs_atr: float            # Bar range / ATR
    body_vs_range: float           # Body / Range (conviction)

    # Context
    direction: str                 # "bull" | "bear" | "neutral"
    closes_near_extreme: bool      # Close near high (bull) or low (bear)

    # Scoring
    impulse_score: float           # 0-100, measures impulse quality

    def __str__(self) -> str:
        if not self.is_impulse:
            return "No impulse"

        emoji = "🚀" if self.is_strong_impulse else "💨"
        return (f"{emoji} Impulse {self.direction} | "
                f"RvA:{self.range_vs_atr:.2f} | "
                f"Body:{self.body_vs_range:.0%} | "
                f"Score:{self.impulse_score:.0f}")

    def write_to(self, notes: List[str], prefix: str = "") -> None:
        """Write log-friendly impulse analysis to notes list"""
        p = f"{prefix}[IMPULSE] " if prefix else "[IMPULSE] "

        if not self.is_impulse:
            notes.append(f"{p}is_impulse=False range_vs_atr={self.range_vs_atr:.2f}")
            return

        notes.append(f"{p}is_impulse=True strong={self.is_strong_impulse} direction={self.direction}")
        notes.append(f"{p}range_vs_atr={self.range_vs_atr:.2f} body_vs_range={self.body_vs_range:.2f}")
        notes.append(f"{p}closes_near_extreme={self.closes_near_extreme} score={self.impulse_score:.1f}")


# =============================================================================
# NEW: EXHAUSTION ANALYSIS DATACLASS
# =============================================================================

@dataclass
class ExhaustionAnalysis:
    """
    Detect exhaustion conditions to avoid chasing extended moves.
    Uses candle's pre-calculated exhaustion_score and expansion_score.
    """
    # Core flags
    is_exhausted: bool              # Move appears exhausted
    is_expanding: bool              # Move is expanding (healthy trend)

    # Scores from Candle (0-100)
    exhaustion_score: float         # Higher = more exhausted
    expansion_score: float          # Higher = more expansion room

    # Context
    bars_in_move: int               # Consecutive bars in direction
    cumulative_range_atr: float     # Total range of move in ATR terms
    direction: str                  # "bull" | "bear" | "neutral"

    # Warnings
    chasing_risk: str               # "high" | "medium" | "low" | "none"

    def __str__(self) -> str:
        if self.is_exhausted:
            return f"⚠️ EXHAUSTED {self.direction} | Score:{self.exhaustion_score:.0f} | Risk:{self.chasing_risk}"
        elif self.is_expanding:
            return f"📈 Expanding {self.direction} | Score:{self.expansion_score:.0f}"
        return f"Neutral | Exh:{self.exhaustion_score:.0f} Exp:{self.expansion_score:.0f}"

    def write_to(self, notes: List[str], prefix: str = "") -> None:
        """Write log-friendly exhaustion analysis to notes list"""
        p = f"{prefix}[EXHAUST] " if prefix else "[EXHAUST] "
        notes.append(f"{p}exhausted={self.is_exhausted} expanding={self.is_expanding} direction={self.direction}")
        notes.append(f"{p}exh_score={self.exhaustion_score:.1f} exp_score={self.expansion_score:.1f}")
        notes.append(f"{p}bars_in_move={self.bars_in_move} cum_range_atr={self.cumulative_range_atr:.2f}")
        notes.append(f"{p}chasing_risk={self.chasing_risk}")


# =============================================================================
# NEW: LOCATION ANALYSIS DATACLASS
# =============================================================================

@dataclass
class LocationAnalysis:
    """Detailed price location analysis relative to support/resistance"""
    # Basic proximity
    at_support: bool               # Close is within tolerance of support
    at_resistance: bool            # Close is within tolerance of resistance

    # Breakout detection
    broke_resistance: bool         # Close > highest nearby resistance
    broke_support: bool            # Close < lowest nearby support

    # Nearest levels
    nearest_support: Optional[float] = None
    nearest_resistance: Optional[float] = None

    # Distances (in ATR)
    distance_to_support_atr: float = 999.0
    distance_to_resistance_atr: float = 999.0

    # For signals
    resistance_overhead: bool = False   # Resistance within 0.5 ATR above close
    support_below: bool = False         # Support within 0.5 ATR below close

    def __str__(self) -> str:
        parts = []
        if self.at_support:
            parts.append("@SUP")
        if self.at_resistance:
            parts.append("@RES")
        if self.broke_resistance:
            parts.append("BROKE_RES🚀")
        if self.broke_support:
            parts.append("BROKE_SUP💥")
        if self.resistance_overhead and not self.at_resistance:
            parts.append(f"RES_NEAR({self.distance_to_resistance_atr:.1f}ATR)")
        if self.support_below and not self.at_support:
            parts.append(f"SUP_NEAR({self.distance_to_support_atr:.1f}ATR)")

        return " | ".join(parts) if parts else "No key levels nearby"

    def write_to(self, notes: List[str], prefix: str = "") -> None:
        """Write log-friendly location analysis"""
        p = f"{prefix}[LOCATION] " if prefix else "[LOCATION] "

        notes.append(f"{p}at_support={self.at_support} at_resistance={self.at_resistance}")
        notes.append(f"{p}broke_resistance={self.broke_resistance} broke_support={self.broke_support}")
        if self.nearest_support:
            notes.append(f"{p}nearest_support={self.nearest_support:.2f} dist={self.distance_to_support_atr:.2f}ATR")
        if self.nearest_resistance:
            notes.append(f"{p}nearest_resistance={self.nearest_resistance:.2f} dist={self.distance_to_resistance_atr:.2f}ATR")


# =============================================================================
# NEW: TWO-BAR PATTERN DATACLASS
# =============================================================================

@dataclass
class TwoBarAnalysis:
    """Two-bar consecutive pattern analysis"""
    pattern: TwoBarPattern
    direction: str                 # "bullish" | "bearish" | "neutral"
    strength: float                # 0-100

    # Component bars
    first_bar_type: BarType
    second_bar_type: BarType

    # Pattern specifics
    trigger_price: Optional[float]  # Price to confirm pattern
    invalidation_price: Optional[float]  # Price that invalidates pattern

    # Context
    at_key_level: bool             # Pattern at support/resistance
    with_volume: bool              # Volume confirms pattern

    def __str__(self) -> str:
        if self.pattern == TwoBarPattern.NONE:
            return "No two-bar pattern"

        emoji = "🟢" if self.direction == "bullish" else "🔴" if self.direction == "bearish" else "⚪"
        trigger_str = f"{self.trigger_price:.2f}" if self.trigger_price else "N/A"
        return (f"{emoji} {self.pattern.value} | "
                f"Strength:{self.strength:.0f} | "
                f"Trigger:{trigger_str}")

    def write_to(self, notes: List[str], prefix: str = "") -> None:
        """Write log-friendly two-bar pattern analysis to notes list"""
        p = f"{prefix}[2BAR] " if prefix else "[2BAR] "

        if self.pattern == TwoBarPattern.NONE:
            notes.append(f"{p}pattern=none")
            return

        notes.append(f"{p}pattern={self.pattern.value} direction={self.direction} strength={self.strength:.1f}")
        notes.append(f"{p}bar1={self.first_bar_type.value} bar2={self.second_bar_type.value}")
        trigger_str = f"{self.trigger_price:.2f}" if self.trigger_price else "none"
        invalid_str = f"{self.invalidation_price:.2f}" if self.invalidation_price else "none"
        notes.append(f"{p}trigger={trigger_str} invalidation={invalid_str}")
        notes.append(f"{p}at_key_level={self.at_key_level} with_volume={self.with_volume}")
    def to_dict(self) -> dict:
        return {
            "pattern": self.pattern.value,
            "direction": self.direction,
            "strength": self.strength,
            "first_bar_type": self.first_bar_type.value,
            "second_bar_type": self.second_bar_type.value,
            "trigger_price": self.trigger_price,
            "invalidation_price": self.invalidation_price,
            "at_key_level": self.at_key_level,
            "with_volume": self.with_volume,
        }


# =============================================================================
# NEW: THREE-BAR PATTERN DATACLASS
# =============================================================================

@dataclass
class ThreeBarAnalysis:
    """Three-bar consecutive pattern analysis"""
    pattern: ThreeBarPattern
    direction: str                  # "bullish" | "bearish" | "neutral"
    strength: float                 # 0-100

    # Component bars
    first_bar_type: BarType
    second_bar_type: BarType
    third_bar_type: BarType

    # Pattern specifics
    trigger_price: Optional[float]      # Price to confirm pattern
    invalidation_price: Optional[float] # Price that invalidates pattern

    # Context
    at_key_level: bool              # Pattern at support/resistance
    with_volume: bool               # Volume confirms pattern
    impulse_present: bool           # Contains impulse bar

    # For 1-2-3 patterns specifically
    pivot_high: Optional[float] = None   # For 123 short
    pivot_low: Optional[float] = None    # For 123 long

    def __str__(self) -> str:
        if self.pattern == ThreeBarPattern.NONE:
            return "No three-bar pattern"

        emoji = "🟢" if self.direction == "bullish" else "🔴" if self.direction == "bearish" else "⚪"
        level_tag = " @LVL" if self.at_key_level else ""
        vol_tag = " +VOL" if self.with_volume else ""
        imp_tag = " 🚀" if self.impulse_present else ""

        trig_str = f"{self.trigger_price:.2f}" if self.trigger_price else "N/A"

        return (f"{emoji} {self.pattern.value}{level_tag}{vol_tag}{imp_tag} | "
                f"Str:{self.strength:.0f} | "
                f"Trig:{trig_str}")

    def write_to(self, notes: List[str], prefix: str = "") -> None:
        """Write log-friendly three-bar pattern analysis to notes list"""
        p = f"{prefix}[3BAR] " if prefix else "[3BAR] "

        if self.pattern == ThreeBarPattern.NONE:
            notes.append(f"{p}pattern=none")
            return

        notes.append(f"{p}pattern={self.pattern.value} direction={self.direction} strength={self.strength:.1f}")
        notes.append(f"{p}bar1={self.first_bar_type.value} bar2={self.second_bar_type.value} bar3={self.third_bar_type.value}")

        trig_str = f"{self.trigger_price:.2f}" if self.trigger_price else "none"
        inv_str = f"{self.invalidation_price:.2f}" if self.invalidation_price else "none"
        notes.append(f"{p}at_key_level={self.at_key_level} with_volume={self.with_volume} impulse={self.impulse_present}")

        if self.pivot_high or self.pivot_low:
            ph_str = f"{self.pivot_high:.2f}" if self.pivot_high else "none"
            pl_str = f"{self.pivot_low:.2f}" if self.pivot_low else "none"
            notes.append(f"{p}pivot_high={ph_str} pivot_low={pl_str}")


# =============================================================================
# CONSOLIDATION ANALYSIS (unchanged)
# =============================================================================

@dataclass
class ConsolidationAnalysis:
    """Analysis of consolidation/squeeze"""
    state: ConsolidationState
    consolidation_high: float
    consolidation_low: float
    range_size: float
    range_size_atr: float
    bars_in_consolidation: int
    inside_bar_count: int
    narrow_bar_count: int
    range_contraction_pct: float
    atr_contraction_pct: float
    body_contraction_pct: float
    is_coiling: bool
    higher_lows_in_consol: int
    lower_highs_in_consol: int
    coil_tightness: float
    breakout_direction_bias: str
    upside_trigger: float
    downside_trigger: float
    squeeze_quality: float

    def __str__(self) -> str:
        if self.state == ConsolidationState.NONE:
            return "No consolidation"
        state_emoji = {
            ConsolidationState.FORMING: "📊",
            ConsolidationState.ESTABLISHED: "📦",
            ConsolidationState.SQUEEZE: "🔥",
            ConsolidationState.BREAKOUT_PENDING: "⚡",
            ConsolidationState.BREAKING_UP: "🚀",
            ConsolidationState.BREAKING_DOWN: "💥",
        }.get(self.state, "")
        return (f"{state_emoji} {self.state.value.upper()} | "
                f"Range: {self.consolidation_low:.2f}-{self.consolidation_high:.2f} ({self.range_size_atr:.1f} ATR) | "
                f"Bars: {self.bars_in_consolidation} | "
                f"Bias: {self.breakout_direction_bias}")

    def write_to(self, notes: List[str], prefix: str = "") -> None:
        """Write log-friendly consolidation analysis to notes list"""
        p = f"{prefix}[CONSOL] " if prefix else "[CONSOL] "

        if self.state == ConsolidationState.NONE:
            notes.append(f"{p}state=none")
            return

        notes.append(f"{p}state={self.state.value} quality={self.squeeze_quality:.1f} bias={self.breakout_direction_bias}")
        notes.append(f"{p}range={self.consolidation_low:.2f}-{self.consolidation_high:.2f} size={self.range_size:.2f} atr_mult={self.range_size_atr:.2f}")
        notes.append(f"{p}bars={self.bars_in_consolidation} inside_bars={self.inside_bar_count} narrow_bars={self.narrow_bar_count}")
        notes.append(f"{p}contraction: range={self.range_contraction_pct:.1f}% atr={self.atr_contraction_pct:.1f}% body={self.body_contraction_pct:.1f}%")
        notes.append(f"{p}coiling={self.is_coiling} tightness={self.coil_tightness:.1f} hl={self.higher_lows_in_consol} lh={self.lower_highs_in_consol}")
        notes.append(f"{p}triggers: up={self.upside_trigger:.2f} down={self.downside_trigger:.2f}")


# =============================================================================
# SIGNAL RESULT DATACLASS
# =============================================================================

@dataclass
class SignalResult:
    """Result from _determine_signal with all signal details"""
    signal: EntrySignal
    entry_now: bool
    trigger_price: Optional[float]
    stop_price: Optional[float]
    reason: str
    strength: SignalStrength
    confidence: float  # 0-100

    def __str__(self) -> str:
        if self.entry_now:
            return f"{self.signal.value} NOW [{self.strength.value}:{self.confidence:.0f}%] - {self.reason}"
        elif self.trigger_price:
            return f"{self.signal.value} @ {self.trigger_price:.2f} [{self.strength.value}:{self.confidence:.0f}%]"
        return f"{self.signal.value} - {self.reason}"


# =============================================================================
# OUTPUT DATACLASS (ENHANCED)
# =============================================================================

@dataclass
class BarAnalysisResult:
    """Complete bar analysis output - ENHANCED"""
    # Bar classification
    bar_type: BarType
    is_bullish: bool
    body_ratio: float

    # Trend context
    trend: TrendState
    bars_in_trend: int

    # Swing structure
    higher_highs: int
    higher_lows: int
    lower_highs: int
    lower_lows: int

    # Setup detection
    setup: SetupType
    setup_quality: float

    # THE ANSWER
    signal: EntrySignal
    entry_now: bool
    trigger_price: Optional[float]
    stop_price: Optional[float]

    # Context
    at_support: bool
    at_resistance: bool
    at_vwap: bool
    is_extended: bool

    # Consecutive bars
    consecutive_bull: int
    consecutive_bear: int

    # Reasoning
    signal_reason: str

    # Signal strength classification
    signal_strength: SignalStrength = SignalStrength.NONE
    signal_strength_confidence: float = 0.0
    signal_strength_reason: str = ""

    # NEW: Two-bar pattern analysis
    two_bar_pattern: Optional[TwoBarAnalysis] = None

    # NEW: Three-bar pattern analysis
    three_bar_pattern: Optional[ThreeBarAnalysis] = None

    # NEW: Volume confirmation
    volume_analysis: Optional[VolumeAnalysis] = None

    # NEW: Impulse analysis
    impulse_analysis: Optional[ImpulseAnalysis] = None

    # NEW: Location analysis
    location_analysis: Optional[LocationAnalysis] = None

    # NEW: Exhaustion analysis
    exhaustion_analysis: Optional[ExhaustionAnalysis] = None

    # Consolidation/Squeeze
    consolidation: Optional[ConsolidationAnalysis] = None

    def __str__(self) -> str:
        # Volume confirmation indicator
        vol_indicator = ""
        if self.volume_analysis:
            if self.volume_analysis.confirmation in [VolumeConfirmation.STRONG_CONFIRM, VolumeConfirmation.CONFIRM]:
                vol_indicator = " +VOL"
            elif self.volume_analysis.confirmation in [VolumeConfirmation.DIVERGENCE, VolumeConfirmation.STRONG_DIVERGENCE]:
                vol_indicator = " -VOL"

        # Impulse indicator
        impulse_indicator = ""
        if self.impulse_analysis and self.impulse_analysis.is_impulse:
            impulse_indicator = " 🚀" if self.impulse_analysis.is_strong_impulse else " 💨"

        # Two-bar pattern indicator
        pattern_indicator = ""
        if self.two_bar_pattern and self.two_bar_pattern.pattern != TwoBarPattern.NONE:
            pattern_indicator = f" [{self.two_bar_pattern.pattern.value}]"

        # Three-bar pattern indicator (takes priority if present)
        if self.three_bar_pattern and self.three_bar_pattern.pattern != ThreeBarPattern.NONE:
            pattern_indicator = f" [{self.three_bar_pattern.pattern.value}]"

        if self.entry_now:
            return f"✅ {self.signal.value.upper()} NOW{vol_indicator}{impulse_indicator}{pattern_indicator} | {self.setup.value} | {self.signal_reason}"
        elif self.signal in [EntrySignal.WAIT_LONG, EntrySignal.WAIT_SHORT]:
            return f"⏳ {self.signal.value.upper()} @ {self.trigger_price:.2f}{vol_indicator}{impulse_indicator}{pattern_indicator} | {self.setup.value}"
        else:
            return f"❌ NO TRADE | {self.trend.value} | {self.signal_reason}"

    def write_to(self, notes: List[str], prefix: str = "", include_components: bool = True) -> None:
        """
        Write comprehensive log-friendly bar analysis to notes list.

        Args:
            notes: List to append log lines to
            prefix: Optional prefix for all lines (e.g., timestamp or bar index)
            include_components: If True, include detailed sub-component logs
        """
        p = f"{prefix}" if prefix else ""

        # Header / Summary
        notes.append(f"{p}{'='*60}")
        notes.append(f"{p}[BAR_ANALYSIS] signal={self.signal.value} entry_now={self.entry_now}")
        notes.append(f"{p}{'='*60}")

        # Bar Classification
        notes.append(f"{p}[BAR] type={self.bar_type.value} bullish={self.is_bullish} body_ratio={self.body_ratio:.2f}")

        # Trend Context
        notes.append(f"{p}[TREND] state={self.trend.value} bars_in_trend={self.bars_in_trend}")
        notes.append(f"{p}[SWING] hh={self.higher_highs} hl={self.higher_lows} lh={self.lower_highs} ll={self.lower_lows}")

        # Consecutive Bars
        notes.append(f"{p}[CONSEC] bull={self.consecutive_bull} bear={self.consecutive_bear}")

        # Location Context
        notes.append(f"{p}[LOCATION] support={self.at_support} resistance={self.at_resistance} vwap={self.at_vwap} extended={self.is_extended}")

        # Setup
        notes.append(f"{p}[SETUP] type={self.setup.value} quality={self.setup_quality:.1f}")

        # Signal Decision
        notes.append(f"{p}[SIGNAL] action={self.signal.value} entry_now={self.entry_now}")
        if self.trigger_price is not None:
            stop_str = f"{self.stop_price:.2f}" if self.stop_price else "none"
            notes.append(f"{p}[SIGNAL] trigger={self.trigger_price:.2f} stop={stop_str}")
        notes.append(f"{p}[SIGNAL] reason={self.signal_reason}")

        # Sub-components (optional detailed breakdown)
        if include_components:
            notes.append(f"{p}---")

            # Impulse analysis
            if self.impulse_analysis:
                self.impulse_analysis.write_to(notes, prefix=p)
            else:
                notes.append(f"{p}[IMPULSE] none")

            # Two-bar pattern
            if self.two_bar_pattern:
                self.two_bar_pattern.write_to(notes, prefix=p)
            else:
                notes.append(f"{p}[2BAR] none")

            # Three-bar pattern
            if self.three_bar_pattern:
                self.three_bar_pattern.write_to(notes, prefix=p)
            else:
                notes.append(f"{p}[3BAR] none")

            # Volume analysis
            if self.volume_analysis:
                self.volume_analysis.write_to(notes, prefix=p)
            else:
                notes.append(f"{p}[VOL] none")

            # Consolidation
            if self.consolidation:
                self.consolidation.write_to(notes, prefix=p)
            else:
                notes.append(f"{p}[CONSOL] none")

        notes.append(f"{p}{'='*60}")

    def to_log_dict(self) -> Dict:
        """
        Return analysis as a flat dictionary for structured logging (JSON, etc.)
        """
        d = {
            # Bar
            "bar_type": self.bar_type.value,
            "is_bullish": self.is_bullish,
            "body_ratio": round(self.body_ratio, 3),

            # Trend
            "trend": self.trend.value,
            "bars_in_trend": self.bars_in_trend,
            "higher_highs": self.higher_highs,
            "higher_lows": self.higher_lows,
            "lower_highs": self.lower_highs,
            "lower_lows": self.lower_lows,

            # Consecutive
            "consecutive_bull": self.consecutive_bull,
            "consecutive_bear": self.consecutive_bear,

            # Location
            "at_support": self.at_support,
            "at_resistance": self.at_resistance,
            "at_vwap": self.at_vwap,
            "is_extended": self.is_extended,

            # Setup
            "setup": self.setup.value,
            "setup_quality": round(self.setup_quality, 1),

            # Signal
            "signal": self.signal.value,
            "entry_now": self.entry_now,
            "trigger_price": round(self.trigger_price, 2) if self.trigger_price else None,
            "stop_price": round(self.stop_price, 2) if self.stop_price else None,
            "signal_reason": self.signal_reason,
        }

        # Two-bar pattern
        if self.two_bar_pattern and self.two_bar_pattern.pattern != TwoBarPattern.NONE:
            d["two_bar_pattern"] = self.two_bar_pattern.pattern.value
            d["two_bar_direction"] = self.two_bar_pattern.direction
            d["two_bar_strength"] = round(self.two_bar_pattern.strength, 1)
            d["two_bar_at_key_level"] = self.two_bar_pattern.at_key_level
            d["two_bar_with_volume"] = self.two_bar_pattern.with_volume
        else:
            d["two_bar_pattern"] = None

        # Three-bar pattern
        if self.three_bar_pattern and self.three_bar_pattern.pattern != ThreeBarPattern.NONE:
            d["three_bar_pattern"] = self.three_bar_pattern.pattern.value
            d["three_bar_direction"] = self.three_bar_pattern.direction
            d["three_bar_strength"] = round(self.three_bar_pattern.strength, 1)
            d["three_bar_trigger"] = round(self.three_bar_pattern.trigger_price, 2) if self.three_bar_pattern.trigger_price else None
            d["three_bar_at_key_level"] = self.three_bar_pattern.at_key_level
            d["three_bar_impulse_present"] = self.three_bar_pattern.impulse_present
        else:
            d["three_bar_pattern"] = None

        # Volume
        if self.volume_analysis:
            d["vol_confirmation"] = self.volume_analysis.confirmation.value
            d["vol_score"] = round(self.volume_analysis.confirmation_score, 1)
            d["rvol"] = round(self.volume_analysis.rvol, 2)
            d["vol_z"] = round(self.volume_analysis.vol_z, 2)
            d["delta_direction"] = self.volume_analysis.delta_direction
            d["delta_aligned"] = self.volume_analysis.delta_aligned
        else:
            d["vol_confirmation"] = None

        # Impulse
        if self.impulse_analysis:
            d["is_impulse"] = self.impulse_analysis.is_impulse
            d["is_strong_impulse"] = self.impulse_analysis.is_strong_impulse
            d["range_vs_atr"] = round(self.impulse_analysis.range_vs_atr, 2)
            d["impulse_direction"] = self.impulse_analysis.direction
            d["impulse_score"] = round(self.impulse_analysis.impulse_score, 1)
        else:
            d["is_impulse"] = None

        # Exhaustion
        if self.exhaustion_analysis:
            d["is_exhausted"] = self.exhaustion_analysis.is_exhausted
            d["exhaustion_score"] = round(self.exhaustion_analysis.exhaustion_score, 1)
            d["expansion_score"] = round(self.exhaustion_analysis.expansion_score, 1)
            d["chasing_risk"] = self.exhaustion_analysis.chasing_risk
            d["bars_in_move"] = self.exhaustion_analysis.bars_in_move
        else:
            d["is_exhausted"] = None

        # Consolidation
        if self.consolidation and self.consolidation.state != ConsolidationState.NONE:
            d["consol_state"] = self.consolidation.state.value
            d["consol_quality"] = round(self.consolidation.squeeze_quality, 1)
            d["consol_bias"] = self.consolidation.breakout_direction_bias
            d["consol_bars"] = self.consolidation.bars_in_consolidation
        else:
            d["consol_state"] = None

        return d

    def to_one_liner(self) -> str:
        """
        Return single-line summary for compact logging.
        Format: SIGNAL|bar_type|trend|setup(quality)|vol_confirm|impulse|2bar_pattern|reason
        """
        parts = [
            f"SIG={self.signal.value}",
            f"BAR={self.bar_type.value}",
            f"TREND={self.trend.value}",
            f"SETUP={self.setup.value}({self.setup_quality:.0f})",
        ]

        if self.impulse_analysis and self.impulse_analysis.is_impulse:
            imp_str = "STRONG" if self.impulse_analysis.is_strong_impulse else "YES"
            parts.append(f"IMP={imp_str}({self.impulse_analysis.impulse_score:.0f})")

        if self.volume_analysis:
            parts.append(f"VOL={self.volume_analysis.confirmation.value}({self.volume_analysis.confirmation_score:.0f})")

        if self.two_bar_pattern and self.two_bar_pattern.pattern != TwoBarPattern.NONE:
            parts.append(f"2BAR={self.two_bar_pattern.pattern.value}")

        if self.three_bar_pattern and self.three_bar_pattern.pattern != ThreeBarPattern.NONE:
            parts.append(f"3BAR={self.three_bar_pattern.pattern.value}")

        # Add exhaustion warning
        if self.exhaustion_analysis and self.exhaustion_analysis.is_exhausted:
            parts.append(f"⚠️EXH={self.exhaustion_analysis.chasing_risk}")

        if self.entry_now:
            parts.append("ENTRY=NOW")
        elif self.trigger_price:
            parts.append(f"TRIG={self.trigger_price:.2f}")

        return " | ".join(parts)


# =============================================================================
# S/R TRACKER - Dynamic Support/Resistance Management
# =============================================================================

class SRLevelState(Enum):
    """State of a support/resistance level"""
    SUPPORT = "support"
    RESISTANCE = "resistance"
    CONFIRMING_SUPPORT = "confirming_support"      # Recently flipped, awaiting confirmation
    CONFIRMING_RESISTANCE = "confirming_resistance"


@dataclass
class SRLevel:
    """A single support/resistance level with state tracking"""
    price: float
    state: SRLevelState
    confirmations: int = 0          # Number of bars confirming this level
    bars_since_break: int = 0       # Bars since level was broken/flipped
    break_bar_idx: Optional[int] = None  # Bar index when broken
    original_state: Optional[SRLevelState] = None  # What it was before flip

    def __hash__(self):
        return hash(self.price)

    def __eq__(self, other):
        if isinstance(other, SRLevel):
            return abs(self.price - other.price) < 0.001
        return False


class SRTracker:
    """
    Dynamic Support/Resistance level tracker.

    Tracks S/R levels across bars and handles:
    - Breaking support → becomes resistance
    - Breaking resistance → becomes support
    - Confirmation logic (2-3 touches to confirm)
    - Level expiration after too many bars without touch

    Usage:
        tracker = SRTracker(tolerance_atr=0.3)
        tracker.add_level(100.0, SRLevelState.SUPPORT)
        tracker.add_level(105.0, SRLevelState.RESISTANCE)

        # Each bar:
        tracker.update(candle, atr)
        support, resistance = tracker.get_levels()

        result = analyzer.analyze(candles, support_levels=support, resistance_levels=resistance)
    """

    def __init__(
        self,
        tolerance_atr: float = 0.3,
        confirmations_needed: int = 2,
        max_bars_without_touch: int = 50
    ):
        self.tolerance_atr = tolerance_atr
        self.confirmations_needed = confirmations_needed
        self.max_bars_without_touch = max_bars_without_touch
        self.levels: Dict[float, SRLevel] = {}
        self.bar_count = 0

    def add_level(self, price: float, state: SRLevelState = SRLevelState.SUPPORT) -> None:
        """Add a new S/R level"""
        # Round to avoid floating point issues
        price = round(price, 4)
        self.levels[price] = SRLevel(
            price=price,
            state=state,
            confirmations=0,
            bars_since_break=0,
            original_state=state
        )

    def add_levels(self, support: List[float] = None, resistance: List[float] = None) -> None:
        """Add multiple levels at once"""
        for s in (support or []):
            self.add_level(s, SRLevelState.SUPPORT)
        for r in (resistance or []):
            self.add_level(r, SRLevelState.RESISTANCE)

    def update(self, candle, atr: float) -> Dict[str, List[float]]:
        """
        Update S/R levels based on new candle.

        Returns dict with:
        - 'broken_support': levels that were broken down through
        - 'broken_resistance': levels that were broken up through
        - 'confirmed_support': levels confirmed as support
        - 'confirmed_resistance': levels confirmed as resistance
        - 'flipped_to_support': resistance that flipped to support
        - 'flipped_to_resistance': support that flipped to resistance
        """
        self.bar_count += 1
        tolerance = atr * self.tolerance_atr

        result = {
            'broken_support': [],
            'broken_resistance': [],
            'confirmed_support': [],
            'confirmed_resistance': [],
            'flipped_to_support': [],
            'flipped_to_resistance': []
        }

        close = candle.close
        high = candle.high
        low = candle.low

        levels_to_update = list(self.levels.values())

        for level in levels_to_update:
            price = level.price

            # Check for break
            if level.state in [SRLevelState.SUPPORT, SRLevelState.CONFIRMING_SUPPORT]:
                # Support broken if close clearly below
                if close < price - tolerance:
                    if level.state == SRLevelState.SUPPORT:
                        result['broken_support'].append(price)
                        result['flipped_to_resistance'].append(price)
                    # Flip to resistance
                    level.state = SRLevelState.CONFIRMING_RESISTANCE
                    level.confirmations = 0
                    level.bars_since_break = 0
                    level.break_bar_idx = self.bar_count
                    level.original_state = SRLevelState.SUPPORT

                # Test/confirm support if price touches and holds
                elif low <= price + tolerance and close > price - tolerance:
                    level.confirmations += 1
                    if level.confirmations >= self.confirmations_needed:
                        if level.state == SRLevelState.CONFIRMING_SUPPORT:
                            result['confirmed_support'].append(price)
                        level.state = SRLevelState.SUPPORT

            elif level.state in [SRLevelState.RESISTANCE, SRLevelState.CONFIRMING_RESISTANCE]:
                # Resistance broken if close clearly above
                if close > price + tolerance:
                    if level.state == SRLevelState.RESISTANCE:
                        result['broken_resistance'].append(price)
                        result['flipped_to_support'].append(price)
                    # Flip to support
                    level.state = SRLevelState.CONFIRMING_SUPPORT
                    level.confirmations = 0
                    level.bars_since_break = 0
                    level.break_bar_idx = self.bar_count
                    level.original_state = SRLevelState.RESISTANCE

                # Test/confirm resistance if price touches and rejected
                elif high >= price - tolerance and close < price + tolerance:
                    level.confirmations += 1
                    if level.confirmations >= self.confirmations_needed:
                        if level.state == SRLevelState.CONFIRMING_RESISTANCE:
                            result['confirmed_resistance'].append(price)
                        level.state = SRLevelState.RESISTANCE

            # Track bars since last break
            if level.break_bar_idx:
                level.bars_since_break = self.bar_count - level.break_bar_idx

        return result

    def get_levels(self) -> Tuple[List[float], List[float]]:
        """
        Get current support and resistance levels.
        Returns (support_levels, resistance_levels)
        """
        support = []
        resistance = []

        for level in self.levels.values():
            if level.state in [SRLevelState.SUPPORT, SRLevelState.CONFIRMING_SUPPORT]:
                support.append(level.price)
            elif level.state in [SRLevelState.RESISTANCE, SRLevelState.CONFIRMING_RESISTANCE]:
                resistance.append(level.price)

        return sorted(support), sorted(resistance)

    def get_level_info(self, price: float) -> Optional[SRLevel]:
        """Get detailed info about a specific level"""
        price = round(price, 4)
        return self.levels.get(price)

    def get_all_levels(self) -> List[SRLevel]:
        """Get all levels with their states"""
        return list(self.levels.values())

    def remove_level(self, price: float) -> None:
        """Remove a level"""
        price = round(price, 4)
        if price in self.levels:
            del self.levels[price]

    def clear(self) -> None:
        """Clear all levels"""
        self.levels.clear()
        self.bar_count = 0

    def __str__(self) -> str:
        support, resistance = self.get_levels()
        return f"SRTracker(S={support}, R={resistance})"


# =============================================================================
# CONFIGURATION (ENHANCED)
# =============================================================================

@dataclass
class BarAnalyzerConfig:
    """Thresholds for bar analysis"""
    # Body ratios
    strong_body_min: float = 0.60
    doji_body_max: float = 0.15
    weak_bar_upper_wick_min: float = 0.35  # NEW: Upper wick > 35% = weak bull

    # Wick ratios
    hammer_wick_min: float = 0.55
    hammer_body_max: float = 0.35

    # Range
    narrow_range_mult: float = 0.6
    wide_range_mult: float = 1.5

    # Trend
    trend_lookback: int = 10
    min_trend_bars: int = 3

    # Extension
    extension_threshold: float = 2.0
    consecutive_for_extended: int = 5

    # Setup quality
    at_level_bonus: float = 20.0
    with_trend_bonus: float = 15.0

    # Consolidation
    # consol_lookback: int = 10
    # consol_min_bars: int = 3
    # consol_range_max_atr: float = 2.0
    # squeeze_range_max_atr: float = 1.2
    # narrow_bar_threshold: float = 0.7
    contraction_threshold: float = 30.0
    coil_min_points: int = 2
    # Consolidation - UPDATED
    consol_min_bars: int = 4  # Minimum bars to form consolidation
    consol_max_lookback: int = 40  # Maximum lookback (don't look too far)
    consol_default_lookback: int = 12  # Fallback if adaptive fails
    consol_range_max_atr: float = 2.5  # Max range for consolidation
    squeeze_range_max_atr: float = 1.5  # Max range for tight squeeze

    # Adaptive detection thresholds
    impulse_break_threshold: float = 1.3  # Bar range > 1.3 ATR = impulse (ends prior consolidation)
    narrow_bar_threshold: float = 0.7  # Bar range < 0.7 ATR = narrow
    consolidation_target_minutes: int = 60  # Target consolidation window in minutes

    # NEW: Consolidation edge vs middle gating (for mean-reversion vs chop suppression)
    consol_edge_pct: float = 0.20  # <=20% from range low/high counts as "at edge"
    consol_middle_low: float = 0.35  # 35%..65% is "middle" (worst area to trade)
    consol_middle_high: float = 0.65

    # NEW: Volume confirmation thresholds
    rvol_high: float = 1.5           # RVOL > 1.5 = high volume
    rvol_low: float = 0.7            # RVOL < 0.7 = low volume
    vol_z_spike: float = 1.5         # Vol z-score > 1.5 = spike
    delta_confidence_min: float = 60  # Min delta confidence for signal
    flow_energy_min: float = 50       # Min flow energy for confirmation

    # NEW: Impulse thresholds
    impulse_threshold: float = 1.0    # range_vs_atr >= this = impulse
    strong_impulse_threshold: float = 1.3  # Strong impulse threshold
    impulse_body_min: float = 0.5     # Min body ratio for quality impulse

    # NEW: Two-bar pattern thresholds
    similar_price_tolerance_atr: float = 0.3  # For double top/bottom detection
    # NEW: Pattern confirmation requirement
    # If True, only ENTER signals are generated when a 2-bar or 3-bar pattern is present
    # Useful for larger timeframes (5-min) where you want more confirmation
    require_multi_bar_pattern: bool = False


# =============================================================================
# UNIFIED BAR ANALYZER (ENHANCED)
# =============================================================================

class BarAnalyzer:
    """
    Enhanced unified bar analyzer optimized for Candle dataclass.

    Leverages pre-calculated Candle fields:
    - Geometry: range, body, body_frac, upper_wick, lower_wick, buying_pressure
    - Volume: rvol (property), rvol_slot_20, vol_z, is_high_rvol, is_very_high_rvol
    - Order flow: delta_proxy, delta_confidence, flow_state, clv, composite_delta
    - Indicators: atr, vwap, ema39, range_vs_atr, supertrend
    - Classification: is_bull_bar, is_strong_bull_bar, is_bear_bar, is_strong_bear_bar
    - Patterns: micro_pattern, absorption_type, divergence_type

    Features:
    - Two-bar consecutive patterns
    - Three-bar patterns (morning star, 1-2-3 reversal, etc.)
    - Volume/order flow confirmation
    - Impulse detection
    - Location analysis (support/resistance)
    - Consolidation/squeeze detection
    """

    def __init__(self, config: BarAnalyzerConfig = None):
        self.config = config or BarAnalyzerConfig()
        self._swing_highs: List[int] = []
        self._swing_lows: List[int] = []
        self._last_trend: TrendState = TrendState.CHOP

    def analyze(
            self,
            candles: List,  # List[Candle]
            ema: float,
            atr: float = None,
            vwap: float = None,
            support_levels: List[float] = None,
            resistance_levels: List[float] = None,
            prior_day_close: float = None,
            bar_timeframe_minutes: int = 5,
    ) -> BarAnalysisResult:
        """
        Analyze candles and return actionable result.

        Args:
            candles: List of Candle objects (newest = last)
            ema: EMA value. If None, uses candle.ema39
            atr: ATR for normalization. If None, uses candle.atr
            vwap: VWAP price. If None, uses candle.vwap
            support_levels: Support prices (can include candle.swing_low)
            resistance_levels: Resistance prices (can include candle.swing_high)
            prior_day_close: Yesterday's close
            bar_timeframe_minutes: Timeframe in minutes (for consolidation lookback)

        Returns:
            BarAnalysisResult with signal, setup, quality, patterns
        """
        if not candles:
            return self._empty_result("No candles")

        current = candles[-1]
        is_bullish = current.close > current.open

        # Use candle's pre-calculated fields if not provided
        if atr is None:
            atr = getattr(current, 'atr', None) or 1.0
        if vwap is None:
            vwap = getattr(current, 'vwap', None)

        # Auto-add swing levels to support/resistance if available
        if support_levels is None:
            support_levels = []
        if resistance_levels is None:
            resistance_levels = []

        # Add candle's swing levels if present
        swing_low = getattr(current, 'swing_low', None)
        swing_high = getattr(current, 'swing_high', None)
        if swing_low and swing_low not in support_levels:
            support_levels = list(support_levels) + [swing_low]
        if swing_high and swing_high not in resistance_levels:
            resistance_levels = list(resistance_levels) + [swing_high]

        # ALWAYS analyze volume and impulse for current bar
        volume_analysis = self._analyze_volume(current, is_bullish)
        impulse_analysis = self._analyze_impulse(current, atr)

        # EARLY SESSION: 1 bar
        if len(candles) == 1:
            result = self._analyze_first_bar(
                candles[0], ema, atr, vwap,
                support_levels, resistance_levels, prior_day_close,
                volume_analysis, impulse_analysis
            )
            # Apply pattern requirement filter if enabled
            if self.config.require_multi_bar_pattern:
                result = self._apply_pattern_requirement(result, None, None, atr)
            return result

        # EARLY SESSION: 2-3 bars
        if len(candles) <= 3:
            result = self._analyze_early_session(
                candles, ema, atr, vwap,
                support_levels, resistance_levels, prior_day_close,
                volume_analysis, impulse_analysis
            )
            # Add two-bar pattern
            two_bar_pattern = None
            three_bar_pattern = None
            if len(candles) >= 2:
                two_bar_pattern = self._detect_two_bar_pattern(
                    candles, atr, support_levels, resistance_levels
                )
                result.two_bar_pattern = two_bar_pattern
            # Add three-bar pattern
            if len(candles) >= 3:
                three_bar_pattern = self._detect_three_bar_pattern(
                    candles, atr, support_levels, resistance_levels
                )
                result.three_bar_pattern = three_bar_pattern

                # Calculate exhaustion for 3-bar patterns
                consecutive_bull, consecutive_bear = self._count_consecutive(candles)
                bull_bars = sum(1 for c in candles if c.close > c.open)
                bear_bars = len(candles) - bull_bars

                if bull_bars > bear_bars:
                    trend_for_exh = TrendState.UP
                    bars_in_trend = bull_bars
                elif bear_bars > bull_bars:
                    trend_for_exh = TrendState.DOWN
                    bars_in_trend = bear_bars
                else:
                    trend_for_exh = TrendState.RANGE
                    bars_in_trend = len(candles)

                exhaustion_analysis = self._analyze_exhaustion(
                    current, candles, atr, is_bullish, consecutive_bull, consecutive_bear,
                    bars_in_trend=bars_in_trend, trend=trend_for_exh, ema=ema, vwap=vwap
                )
                result.exhaustion_analysis = exhaustion_analysis

                # If three-bar pattern found, determine correct setup type and signal
                if result.three_bar_pattern and result.three_bar_pattern.pattern != ThreeBarPattern.NONE:
                    three_bar = result.three_bar_pattern
                    current = candles[-1]

                    # Classify pattern as reversal vs continuation
                    reversal_patterns = {
                        ThreeBarPattern.MORNING_STAR,
                        ThreeBarPattern.THREE_INSIDE_UP,
                        ThreeBarPattern.THREE_OUTSIDE_UP,
                        ThreeBarPattern.ONE_TWO_THREE_LONG,
                        ThreeBarPattern.BEAR_TRAP,
                        ThreeBarPattern.EVENING_STAR,
                        ThreeBarPattern.THREE_INSIDE_DOWN,
                        ThreeBarPattern.THREE_OUTSIDE_DOWN,
                        ThreeBarPattern.ONE_TWO_THREE_SHORT,
                        ThreeBarPattern.BULL_TRAP,
                    }

                    continuation_patterns = {
                        ThreeBarPattern.THREE_WHITE_SOLDIERS,
                        ThreeBarPattern.IMPULSE_PULLBACK_LONG,
                        ThreeBarPattern.THREE_BLACK_CROWS,
                        ThreeBarPattern.IMPULSE_PULLBACK_SHORT,
                    }

                    breakout_patterns = {
                        ThreeBarPattern.SQUEEZE_BREAKOUT_LONG,
                        ThreeBarPattern.SQUEEZE_BREAKOUT_SHORT,
                    }

                    if three_bar.direction == "bullish":
                        if three_bar.pattern in reversal_patterns:
                            result.setup = SetupType.REVERSAL_LONG
                        elif three_bar.pattern in continuation_patterns:
                            result.setup = SetupType.CONTINUATION_LONG
                        elif three_bar.pattern in breakout_patterns:
                            result.setup = SetupType.BREAKOUT_LONG
                        else:
                            result.setup = SetupType.PULLBACK_LONG

                        result.setup_quality = three_bar.strength
                        result.trigger_price = three_bar.trigger_price
                        result.stop_price = three_bar.invalidation_price

                        # Check if current bar already confirmed the pattern
                        # (close >= trigger AND strong/impulse bar)
                        bar_confirmed = (
                                current.close >= three_bar.trigger_price and
                                (result.bar_type in [BarType.STRONG_BULL, BarType.ENGULFING_BULL, BarType.HAMMER] or
                                 (result.impulse_analysis and result.impulse_analysis.is_impulse))
                        )

                        if bar_confirmed:
                            result.signal = EntrySignal.ENTER_LONG
                            result.entry_now = True
                            result.signal_reason = f"Three-bar confirmed: {three_bar.pattern.value}"
                        else:
                            result.signal = EntrySignal.WAIT_LONG
                            result.entry_now = False
                            result.signal_reason = f"Three-bar: {three_bar.pattern.value} - wait for {three_bar.trigger_price:.2f}"

                    elif three_bar.direction == "bearish":
                        if three_bar.pattern in reversal_patterns:
                            result.setup = SetupType.REVERSAL_SHORT
                        elif three_bar.pattern in continuation_patterns:
                            result.setup = SetupType.CONTINUATION_SHORT
                        elif three_bar.pattern in breakout_patterns:
                            result.setup = SetupType.BREAKOUT_SHORT
                        else:
                            result.setup = SetupType.PULLBACK_SHORT

                        result.setup_quality = three_bar.strength
                        result.trigger_price = three_bar.trigger_price
                        result.stop_price = three_bar.invalidation_price

                        # Check if current bar already confirmed the pattern
                        bar_confirmed = (
                                current.close <= three_bar.trigger_price and
                                (result.bar_type in [BarType.STRONG_BEAR, BarType.ENGULFING_BEAR,
                                                     BarType.SHOOTING_STAR] or
                                 (result.impulse_analysis and result.impulse_analysis.is_impulse))
                        )

                        if bar_confirmed:
                            result.signal = EntrySignal.ENTER_SHORT
                            result.entry_now = True
                            result.signal_reason = f"Three-bar confirmed: {three_bar.pattern.value}"
                        else:
                            result.signal = EntrySignal.WAIT_SHORT
                            result.entry_now = False
                            result.signal_reason = f"Three-bar: {three_bar.pattern.value} - wait for {three_bar.trigger_price:.2f}"

                    # Apply exhaustion filtering for continuation patterns
                    if exhaustion_analysis and exhaustion_analysis.is_exhausted:
                        if three_bar.pattern in continuation_patterns:
                            if exhaustion_analysis.chasing_risk in ["high", "medium"]:
                                if result.entry_now:
                                    if result.signal == EntrySignal.ENTER_LONG:
                                        result.signal = EntrySignal.WAIT_LONG
                                    elif result.signal == EntrySignal.ENTER_SHORT:
                                        result.signal = EntrySignal.WAIT_SHORT
                                    result.entry_now = False
                                    result.signal_reason = f"Exhausted {three_bar.pattern.value} - avoid chasing ({exhaustion_analysis.chasing_risk} risk)"
                                    result.setup_quality = max(0, result.setup_quality - 25)

            # Apply pattern requirement filter if enabled
            if self.config.require_multi_bar_pattern:
                result = self._apply_pattern_requirement(result, two_bar_pattern, three_bar_pattern, atr)
            return result

        # FULL ANALYSIS: 4+ bars
        prior = candles[-2]

        # 1. Classify current bar
        bar_type, is_bullish, body_ratio = self._classify_bar(current, prior, atr)

        # 2. Count consecutive bars
        consecutive_bull, consecutive_bear = self._count_consecutive(candles)

        # 3. Detect swings and trend
        self._update_swings(candles)
        trend, bars_in_trend = self._determine_trend(candles)

        # 4. Detailed location analysis with full candle context
        # This handles S/R flip logic using open/high/low/close, not just close
        location_analysis = self._analyze_location(current, support_levels, resistance_levels, atr)

        # Use location analysis results for at_support/at_resistance
        at_support = location_analysis.at_support
        at_resistance = location_analysis.at_resistance
        at_vwap = abs(current.close - vwap) < atr * 0.3 if vwap else False

        # 5. Check extension
        is_extended = self._is_extended(current, candles, ema, atr)

        # 6. Volume and impulse already analyzed above

        # 6b. Analyze exhaustion using candle's pre-calculated scores
        exhaustion_analysis = self._analyze_exhaustion(
            current, candles, atr, is_bullish, consecutive_bull, consecutive_bear,
            bars_in_trend=bars_in_trend, trend=trend, ema=ema, vwap=vwap
        )

        # 7. Detect two-bar patterns
        two_bar_pattern = self._detect_two_bar_pattern(
            candles, atr, support_levels, resistance_levels
        )

        # 7b. Detect three-bar patterns
        three_bar_pattern = self._detect_three_bar_pattern(
            candles, atr, support_levels, resistance_levels
        ) if len(candles) >= 3 else self._empty_three_bar()

        # 8. Detect setup (now considers impulse, two-bar patterns, three-bar patterns, volume, location)
        setup, setup_quality = self._detect_setup(
            bar_type, trend, bars_in_trend, at_support, at_resistance, at_vwap,
            candles, consecutive_bull, consecutive_bear,
            two_bar_pattern, volume_analysis, impulse_analysis,
            location_analysis, three_bar_pattern
        )

        # 9. Determine signal (now considers volume, impulse, and location)
        signal_result = self._determine_signal(
            bar_type, trend, setup, is_extended,
            current, prior, candles, atr,
            volume_analysis, two_bar_pattern, impulse_analysis,
            location_analysis, three_bar_pattern
        )
        signal = signal_result.signal
        entry_now = signal_result.entry_now
        trigger_price = signal_result.trigger_price
        stop_price = signal_result.stop_price
        reason = signal_result.reason
        signal_strength = signal_result.strength
        signal_confidence = signal_result.confidence

        # 10. Analyze consolidation/squeeze
        consolidation = self._analyze_consolidation(candles, atr, trend, bar_timeframe_minutes)

        # 11. Enhance setup/signal based on consolidation breakout
        if consolidation.state == ConsolidationState.BREAKING_UP and setup == SetupType.NONE:
            setup = SetupType.BREAKOUT_LONG
            setup_quality = max(consolidation.squeeze_quality, 60)
            signal_result = self._determine_signal(
                bar_type, trend, setup, is_extended, current, prior, candles, atr,
                volume_analysis, two_bar_pattern, impulse_analysis, location_analysis, three_bar_pattern
            )
            signal = signal_result.signal
            entry_now = signal_result.entry_now
            trigger_price = signal_result.trigger_price
            stop_price = signal_result.stop_price
            reason = signal_result.reason
            signal_strength = signal_result.strength
            signal_confidence = signal_result.confidence
        elif consolidation.state == ConsolidationState.BREAKING_DOWN and setup == SetupType.NONE:
            setup = SetupType.BREAKOUT_SHORT
            setup_quality = max(consolidation.squeeze_quality, 60)
            signal_result = self._determine_signal(
                bar_type, trend, setup, is_extended, current, prior, candles, atr,
                volume_analysis, two_bar_pattern, impulse_analysis, location_analysis, three_bar_pattern
            )
            signal = signal_result.signal
            entry_now = signal_result.entry_now
            trigger_price = signal_result.trigger_price
            stop_price = signal_result.stop_price
            reason = signal_result.reason
            signal_strength = signal_result.strength
            signal_confidence = signal_result.confidence

        # 11b. COILING BREAKOUT DETECTION
        # Only process if we haven't already detected a breakout
        if (consolidation.state in [ConsolidationState.ESTABLISHED, ConsolidationState.SQUEEZE,
                                    ConsolidationState.BREAKOUT_PENDING, ConsolidationState.FORMING]
                and setup not in [SetupType.BREAKOUT_LONG, SetupType.BREAKOUT_SHORT]):

            # Bullish coiling breakout
            bullish_coil = (
                    consolidation.is_coiling and
                    consolidation.higher_lows_in_consol >= 4 and
                    current.close > consolidation.consolidation_high and
                    current.close > current.open
            )

            # Bearish coiling breakout
            bearish_coil = (
                    consolidation.is_coiling and
                    consolidation.lower_highs_in_consol >= 4 and
                    current.close < consolidation.consolidation_low and
                    current.close < current.open
            )

            if bullish_coil and setup not in [SetupType.BREAKOUT_LONG]:
                setup = SetupType.BREAKOUT_LONG

                coil_quality = 50.0
                coil_quality += min(consolidation.higher_lows_in_consol * 3, 20)

                if bar_type in [BarType.STRONG_BULL, BarType.ENGULFING_BULL]:
                    coil_quality += 15
                elif bar_type in [BarType.BULL, BarType.HAMMER]:
                    coil_quality += 8

                if impulse_analysis and impulse_analysis.is_impulse:
                    coil_quality += 10

                if volume_analysis:
                    if volume_analysis.confirmation == VolumeConfirmation.STRONG_CONFIRM:
                        coil_quality += 15
                    elif volume_analysis.confirmation == VolumeConfirmation.CONFIRM:
                        coil_quality += 10
                    elif volume_analysis.confirmation in [VolumeConfirmation.DIVERGENCE,
                                                          VolumeConfirmation.STRONG_DIVERGENCE]:
                        coil_quality -= 15

                if consolidation.range_size_atr < 1.5:
                    coil_quality += 10
                elif consolidation.range_size_atr > 3.0:
                    coil_quality -= 10

                setup_quality = min(100, max(setup_quality, coil_quality))
                stop_price = consolidation.consolidation_low - atr * 0.1

                signal_result = self._determine_signal(
                    bar_type, trend, setup, is_extended, current, prior, candles, atr,
                    volume_analysis, two_bar_pattern, impulse_analysis, location_analysis, three_bar_pattern
                )
                signal = signal_result.signal
                entry_now = signal_result.entry_now
                trigger_price = signal_result.trigger_price
                reason = f"Coiling breakout: {consolidation.higher_lows_in_consol} higher lows"
                signal_strength = signal_result.strength
                signal_confidence = signal_result.confidence

            elif bearish_coil and setup not in [SetupType.BREAKOUT_SHORT]:
                setup = SetupType.BREAKOUT_SHORT

                coil_quality = 50.0
                coil_quality += min(consolidation.lower_highs_in_consol * 3, 20)

                if bar_type in [BarType.STRONG_BEAR, BarType.ENGULFING_BEAR]:
                    coil_quality += 15
                elif bar_type in [BarType.BEAR, BarType.SHOOTING_STAR]:
                    coil_quality += 8

                if impulse_analysis and impulse_analysis.is_impulse:
                    coil_quality += 10

                if volume_analysis:
                    if volume_analysis.confirmation == VolumeConfirmation.STRONG_CONFIRM:
                        coil_quality += 15
                    elif volume_analysis.confirmation == VolumeConfirmation.CONFIRM:
                        coil_quality += 10
                    elif volume_analysis.confirmation in [VolumeConfirmation.DIVERGENCE,
                                                          VolumeConfirmation.STRONG_DIVERGENCE]:
                        coil_quality -= 15

                if consolidation.range_size_atr < 1.5:
                    coil_quality += 10
                elif consolidation.range_size_atr > 3.0:
                    coil_quality -= 10

                setup_quality = min(100, max(setup_quality, coil_quality))
                stop_price = consolidation.consolidation_high + atr * 0.1

                signal_result = self._determine_signal(
                    bar_type, trend, setup, is_extended, current, prior, candles, atr,
                    volume_analysis, two_bar_pattern, impulse_analysis, location_analysis, three_bar_pattern
                )
                signal = signal_result.signal
                entry_now = signal_result.entry_now
                trigger_price = signal_result.trigger_price
                reason = f"Coiling breakout: {consolidation.lower_highs_in_consol} lower highs"
                signal_strength = signal_result.strength
                signal_confidence = signal_result.confidence

        # 12. SUPPRESS signals inside consolidation without confirmation
        if entry_now and signal in [EntrySignal.ENTER_LONG, EntrySignal.ENTER_SHORT]:
            in_consol = consolidation.state in [
                ConsolidationState.FORMING,
                ConsolidationState.ESTABLISHED,
                ConsolidationState.BREAKOUT_PENDING,
                ConsolidationState.SQUEEZE
            ]

            if in_consol and consolidation.consolidation_high and consolidation.consolidation_low:
                inside_range = consolidation.consolidation_low < current.close < consolidation.consolidation_high

                range_high = consolidation.consolidation_high
                range_low = consolidation.consolidation_low
                range_size = max(range_high - range_low, 1e-9)
                range_pos = (current.close - range_low) / range_size

                near_low_edge = range_pos <= self.config.consol_edge_pct
                near_high_edge = range_pos >= (1.0 - self.config.consol_edge_pct)
                in_middle = self.config.consol_middle_low <= range_pos <= self.config.consol_middle_high

                is_mean_reversion_setup = setup in [
                    SetupType.REVERSAL_LONG,
                    SetupType.REVERSAL_SHORT,
                    SetupType.TWO_BAR_REVERSAL_LONG,
                    SetupType.TWO_BAR_REVERSAL_SHORT
                ]

                mean_rev_aligned = ((signal == EntrySignal.ENTER_LONG and near_low_edge) or
                                    (signal == EntrySignal.ENTER_SHORT and near_high_edge))

                bypass_suppression_for_edge_fade = is_mean_reversion_setup and mean_rev_aligned

                is_chop = trend in [TrendState.CHOP, TrendState.RANGE]
                has_neutral_bias = consolidation.breakout_direction_bias == "neutral"
                low_volume = (volume_analysis and
                              volume_analysis.rvol < 1.0 and
                              volume_analysis.confirmation_score < 70)
                no_impulse = not (impulse_analysis and impulse_analysis.is_impulse)

                opposing_bias = (
                        (signal == EntrySignal.ENTER_LONG and consolidation.breakout_direction_bias == "down") or
                        (signal == EntrySignal.ENTER_SHORT and consolidation.breakout_direction_bias == "up")
                )

                if inside_range:
                    allowed_edge_fade = False

                    if is_mean_reversion_setup:
                        if in_middle or not mean_rev_aligned:
                            if signal == EntrySignal.ENTER_LONG:
                                signal = EntrySignal.WAIT_LONG
                                trigger_price = range_high
                                reason = f"In consolidation - wait for low edge {trigger_price:.2f}"
                            else:
                                signal = EntrySignal.WAIT_SHORT
                                trigger_price = range_low
                                reason = f"In consolidation - wait for high edge {trigger_price:.2f}"
                            entry_now = False
                            setup_quality = max(0, round(setup_quality * 0.90))
                        else:
                            allowed_edge_fade = True
                            if opposing_bias:
                                setup_quality = max(0, round(setup_quality * 0.90))
                                reason = f"Edge fade allowed (bias={consolidation.breakout_direction_bias})"
                            else:
                                setup_quality = max(0, round(setup_quality * 0.95))

                    if not allowed_edge_fade and entry_now and signal in [EntrySignal.ENTER_LONG,
                                                                          EntrySignal.ENTER_SHORT]:
                        if is_chop and has_neutral_bias:
                            has_confirmation = (
                                    (volume_analysis and volume_analysis.confirmation_score >= 75) or
                                    (impulse_analysis and impulse_analysis.is_impulse)
                            )
                            if not has_confirmation:
                                if signal == EntrySignal.ENTER_LONG:
                                    signal = EntrySignal.WAIT_LONG
                                    trigger_price = consolidation.upside_trigger
                                    reason = f"In consolidation (neutral bias, no confirm) - wait for {trigger_price:.2f}"
                                else:
                                    signal = EntrySignal.WAIT_SHORT
                                    trigger_price = consolidation.downside_trigger
                                    reason = f"In consolidation (neutral bias, no confirm) - wait for {trigger_price:.2f}"
                                entry_now = False
                                setup_quality = max(0, round(setup_quality * 0.80))

                        elif opposing_bias:
                            signal = EntrySignal.NO_TRADE
                            entry_now = False
                            trigger_price = None
                            stop_price = None
                            reason = f"In consolidation with opposing bias ({consolidation.breakout_direction_bias})"
                            setup = SetupType.NONE
                            setup_quality = 0

                        elif is_chop and low_volume and no_impulse:
                            if signal == EntrySignal.ENTER_LONG:
                                signal = EntrySignal.WAIT_LONG
                                trigger_price = consolidation.upside_trigger
                                reason = f"In consolidation (low volume) - wait for {trigger_price:.2f}"
                            else:
                                signal = EntrySignal.WAIT_SHORT
                                trigger_price = consolidation.downside_trigger
                                reason = f"In consolidation (low volume) - wait for {trigger_price:.2f}"
                            entry_now = False
                            setup_quality = max(0, round(setup_quality * 0.85))

        # 13. SUPPRESS signals when exhausted (avoid chasing)
        if entry_now and exhaustion_analysis and exhaustion_analysis.is_exhausted:
            if exhaustion_analysis.chasing_risk in ["high", "medium"]:
                if signal == EntrySignal.ENTER_LONG:
                    signal = EntrySignal.WAIT_LONG
                    reason = f"Exhausted move - avoid chasing ({exhaustion_analysis.chasing_risk} risk)"
                elif signal == EntrySignal.ENTER_SHORT:
                    signal = EntrySignal.WAIT_SHORT
                    reason = f"Exhausted move - avoid chasing ({exhaustion_analysis.chasing_risk} risk)"
                entry_now = False
                quality_penalty = 30 if exhaustion_analysis.chasing_risk == "high" else 15
                setup_quality = max(0, setup_quality - quality_penalty)

        # =================================================================
        # 14. REQUIRE MULTI-BAR PATTERN CONFIRMATION (if enabled)
        # =================================================================
        if self.config.require_multi_bar_pattern and entry_now:
            has_aligned_pattern = False

            # Check 2-bar pattern
            if two_bar_pattern and two_bar_pattern.pattern != TwoBarPattern.NONE:
                if ((signal == EntrySignal.ENTER_LONG and two_bar_pattern.direction == "bullish") or
                        (signal == EntrySignal.ENTER_SHORT and two_bar_pattern.direction == "bearish")):
                    has_aligned_pattern = True

            # Check 3-bar pattern (takes priority)
            if three_bar_pattern and three_bar_pattern.pattern != ThreeBarPattern.NONE:
                if ((signal == EntrySignal.ENTER_LONG and three_bar_pattern.direction == "bullish") or
                        (signal == EntrySignal.ENTER_SHORT and three_bar_pattern.direction == "bearish")):
                    has_aligned_pattern = True

            if not has_aligned_pattern:
                # Downgrade ENTER → WAIT
                if signal == EntrySignal.ENTER_LONG:
                    signal = EntrySignal.WAIT_LONG
                    trigger_price = current.high
                    reason = f"No 2/3-bar pattern - wait for {trigger_price:.2f}"
                elif signal == EntrySignal.ENTER_SHORT:
                    signal = EntrySignal.WAIT_SHORT
                    trigger_price = current.low
                    reason = f"No 2/3-bar pattern - wait for {trigger_price:.2f}"
                entry_now = False
                signal_strength = SignalStrength.WEAK
                signal_confidence = max(30, signal_confidence - 20)

        return BarAnalysisResult(
            bar_type=bar_type,
            is_bullish=is_bullish,
            body_ratio=body_ratio,
            trend=trend,
            bars_in_trend=bars_in_trend,
            higher_highs=self._count_hh(),
            higher_lows=self._count_hl(),
            lower_highs=self._count_lh(),
            lower_lows=self._count_ll(),
            setup=setup,
            setup_quality=setup_quality,
            signal=signal,
            entry_now=entry_now,
            trigger_price=trigger_price,
            stop_price=stop_price,
            at_support=at_support,
            at_resistance=at_resistance,
            at_vwap=at_vwap,
            is_extended=is_extended,
            consecutive_bull=consecutive_bull,
            consecutive_bear=consecutive_bear,
            signal_reason=reason,
            signal_strength=signal_strength,
            signal_strength_confidence=signal_confidence,
            signal_strength_reason=reason,
            two_bar_pattern=two_bar_pattern,
            three_bar_pattern=three_bar_pattern,
            volume_analysis=volume_analysis,
            impulse_analysis=impulse_analysis,
            location_analysis=location_analysis,
            exhaustion_analysis=exhaustion_analysis,
            consolidation=consolidation
        )

    def _apply_pattern_requirement(
            self,
            result: BarAnalysisResult,
            two_bar_pattern: Optional[TwoBarAnalysis],
            three_bar_pattern: Optional[ThreeBarAnalysis],
            atr: float
    ) -> BarAnalysisResult:
        """
        Apply multi-bar pattern requirement filter.
        Downgrades ENTER signals to WAIT if no aligned 2/3-bar pattern is present.
        """
        if not result.entry_now:
            return result

        has_aligned_pattern = False

        # Check 2-bar pattern
        if two_bar_pattern and two_bar_pattern.pattern != TwoBarPattern.NONE:
            if ((result.signal == EntrySignal.ENTER_LONG and two_bar_pattern.direction == "bullish") or
                    (result.signal == EntrySignal.ENTER_SHORT and two_bar_pattern.direction == "bearish")):
                has_aligned_pattern = True

        # Check 3-bar pattern
        if three_bar_pattern and three_bar_pattern.pattern != ThreeBarPattern.NONE:
            if ((result.signal == EntrySignal.ENTER_LONG and three_bar_pattern.direction == "bullish") or
                    (result.signal == EntrySignal.ENTER_SHORT and three_bar_pattern.direction == "bearish")):
                has_aligned_pattern = True

        if has_aligned_pattern:
            return result

        # Downgrade ENTER → WAIT
        if result.signal == EntrySignal.ENTER_LONG:
            result.signal = EntrySignal.WAIT_LONG
            result.trigger_price = result.trigger_price or (result.stop_price + atr if result.stop_price else None)
            result.signal_reason = f"No 2/3-bar pattern - wait for trigger"
        elif result.signal == EntrySignal.ENTER_SHORT:
            result.signal = EntrySignal.WAIT_SHORT
            result.trigger_price = result.trigger_price or (result.stop_price - atr if result.stop_price else None)
            result.signal_reason = f"No 2/3-bar pattern - wait for trigger"

        result.entry_now = False
        result.signal_strength = SignalStrength.WEAK
        result.signal_strength_confidence = max(30, result.signal_strength_confidence - 20)

        return result
    # =========================================================================
    # BAR CLASSIFICATION (ENHANCED with WEAK_BULL/WEAK_BEAR)
    # =========================================================================

    def _classify_bar(self, current, prior, atr: float) -> Tuple[BarType, bool, float]:
        """
        Classify the current bar using Candle's pre-calculated fields and properties.

        Uses Candle fields:
        - range, body, body_frac, upper_wick, lower_wick
        - is_strong_bull_bar, is_strong_bear_bar, is_bull_bar, is_bear_bar
        - is_weak_bear_bar
        - is_inside_bar(prior) method
        """
        o, h, l, c = current.open, current.high, current.low, current.close

        # Use pre-calculated fields if available
        body = getattr(current, 'body', None) or getattr(current, 'body_size', None) or abs(c - o)
        range_size = getattr(current, 'range', None) or getattr(current, 'range_size', None) or (h - l)

        if range_size == 0:
            return BarType.DOJI, True, 0.0

        body_ratio = getattr(current, 'body_frac', None) or (body / range_size)
        is_bullish = c > o

        # Use pre-calculated wicks if available
        upper_wick = getattr(current, 'upper_wick', None) or (h - max(o, c))
        lower_wick = getattr(current, 'lower_wick', None) or (min(o, c) - l)
        upper_ratio = upper_wick / range_size if range_size > 0 else 0
        lower_ratio = lower_wick / range_size if range_size > 0 else 0

        # Prior bar info for engulfing
        prior_body = abs(prior.close - prior.open)
        prior_bullish = prior.close > prior.open
        prior_body_high = max(prior.open, prior.close)
        prior_body_low = min(prior.open, prior.close)
        current_body_high = max(o, c)
        current_body_low = min(o, c)

        # Inside bar - use Candle's method if available
        is_inside = False
        if hasattr(current, 'is_inside_bar') and callable(current.is_inside_bar):
            try:
                is_inside = current.is_inside_bar(prior)
            except:
                is_inside = h <= prior.high and l >= prior.low
        else:
            is_inside = h <= prior.high and l >= prior.low

        if is_inside:
            return BarType.INSIDE_BAR, is_bullish, body_ratio

        # Engulfing patterns - check Candle method if available
        if hasattr(current, 'is_bearish_engulfing') and callable(current.is_bearish_engulfing):
            try:
                if current.is_bearish_engulfing(prior):
                    return BarType.ENGULFING_BEAR, is_bullish, body_ratio
            except:
                pass

        if (not prior_bullish and is_bullish and
            current_body_low <= prior_body_low and current_body_high >= prior_body_high and
            body > prior_body * 0.5):
            return BarType.ENGULFING_BULL, is_bullish, body_ratio

        if (prior_bullish and not is_bullish and
            current_body_low <= prior_body_low and current_body_high >= prior_body_high and
            body > prior_body * 0.5):
            return BarType.ENGULFING_BEAR, is_bullish, body_ratio

        # Outside bar
        if h > prior.high and l < prior.low:
            return BarType.OUTSIDE_BAR, is_bullish, body_ratio

        # Doji
        if body_ratio < self.config.doji_body_max:
            return BarType.DOJI, is_bullish, body_ratio

        # Hammer
        if lower_ratio > self.config.hammer_wick_min and body_ratio < self.config.hammer_body_max:
            return BarType.HAMMER, is_bullish, body_ratio

        # Shooting star
        if upper_ratio > self.config.hammer_wick_min and body_ratio < self.config.hammer_body_max:
            return BarType.SHOOTING_STAR, is_bullish, body_ratio

        # Weak bull (green body but large upper wick showing rejection)
        # Can use Candle's has_upper_wick_long method if available
        has_long_upper = getattr(current, 'is_upper_wick_long', None)
        if has_long_upper is None:
            has_long_upper = upper_ratio >= self.config.weak_bar_upper_wick_min
        if is_bullish and has_long_upper:
            return BarType.WEAK_BULL, is_bullish, body_ratio

        # Weak bear - use Candle's is_weak_bear_bar property if available
        is_weak_bear = getattr(current, 'is_weak_bear_bar', None)
        if is_weak_bear is None:
            is_weak_bear = not is_bullish and lower_ratio >= self.config.weak_bar_upper_wick_min
        if is_weak_bear:
            return BarType.WEAK_BEAR, is_bullish, body_ratio

        # Strong bar - use Candle's is_strong_bull_bar/is_strong_bear_bar if available
        is_strong_bull = getattr(current, 'is_strong_bull_bar', None)
        is_strong_bear = getattr(current, 'is_strong_bear_bar', None)

        if is_strong_bull:
            return BarType.STRONG_BULL, is_bullish, body_ratio
        if is_strong_bear:
            return BarType.STRONG_BEAR, is_bullish, body_ratio
        if body_ratio >= self.config.strong_body_min:
            return BarType.STRONG_BULL if is_bullish else BarType.STRONG_BEAR, is_bullish, body_ratio

        # Narrow range
        if atr > 0 and range_size < atr * self.config.narrow_range_mult:
            return BarType.NARROW_RANGE, is_bullish, body_ratio

        # Wide range
        if atr > 0 and range_size > atr * self.config.wide_range_mult:
            return BarType.WIDE_RANGE, is_bullish, body_ratio

        # Regular bar - can use Candle's is_bull_bar/is_bear_bar
        return BarType.BULL if is_bullish else BarType.BEAR, is_bullish, body_ratio

    # =========================================================================
    # NEW: VOLUME/ORDER FLOW ANALYSIS
    # =========================================================================

    def _analyze_volume(self, candle, is_bullish: bool) -> VolumeAnalysis:
        """
        Analyze volume and order flow confirmation using Candle's pre-calculated fields.

        Uses Candle fields:
        - rvol property (smart fallback: rvol_slot_20 -> rvol_cum_20 -> intraday_rvol_20)
        - vol_z: Volume z-score
        - delta_proxy: Order flow delta (+ve = buying, -ve = selling)
        - delta_confidence: Confidence in delta direction (0-100)
        - is_high_rvol, is_very_high_rvol: Convenience properties
        - clv: Close Location Value [-1, 1]
        - composite_delta: Weighted combo of delta_proxy & vwap_delta
        """
        # Use Candle's rvol property (has smart fallback logic)
        rvol = getattr(candle, 'rvol', None) or 1.0

        # Volume z-score
        vol_z = getattr(candle, 'vol_z', None) or getattr(candle, 'vol_z_session', None) or 0.0

        # Delta/flow metrics - prefer composite_delta if available
        delta_proxy = getattr(candle, 'composite_delta', None) or getattr(candle, 'delta_proxy', None) or 0.0
        delta_confidence = getattr(candle, 'delta_confidence', None) or 50

        # Determine delta direction
        if delta_proxy > 0:
            delta_direction = "bull"
        elif delta_proxy < 0:
            delta_direction = "bear"
        else:
            delta_direction = "neutral"

        # Check alignment
        price_direction = "bull" if is_bullish else "bear"
        delta_aligned = (delta_direction == price_direction) or delta_direction == "neutral"

        # Volume expanding? Use pre-calculated properties if available
        is_high_rvol = getattr(candle, 'is_high_rvol', None)
        is_very_high_rvol = getattr(candle, 'is_very_high_rvol', None)

        if is_high_rvol is not None:
            volume_expanding = is_high_rvol
        else:
            volume_expanding = rvol > 1.1 or vol_z > 0.5

        # Calculate confirmation score
        confirmation_score = 50.0  # Base

        # RVOL contribution
        if is_very_high_rvol or rvol >= self.config.rvol_high:
            if delta_aligned:
                confirmation_score += 25
            else:
                confirmation_score -= 20  # High volume against = bearish signal
        elif rvol <= self.config.rvol_low:
            confirmation_score -= 10  # Low volume = weak

        # Vol-Z spike contribution
        if vol_z >= self.config.vol_z_spike:
            if delta_aligned:
                confirmation_score += 15
            else:
                confirmation_score -= 10

        # Delta confidence contribution
        if delta_confidence >= self.config.delta_confidence_min:
            if delta_aligned:
                confirmation_score += 20
            else:
                confirmation_score -= 20

        # Bonus for pattern confluence if available
        pattern_confluence = getattr(candle, 'pattern_confluence', None)
        if pattern_confluence:
            confirmation_score += 10

        confirmation_score = max(0, min(100, confirmation_score))

        # Determine confirmation level - consider both score AND factors
        if confirmation_score >= 75:
            if volume_expanding and delta_aligned:
                confirmation = VolumeConfirmation.STRONG_CONFIRM
            elif delta_aligned:
                # Good delta but low volume - still confirming but not strong
                confirmation = VolumeConfirmation.CONFIRM
            else:
                # High score but delta against - shouldn't happen often, be cautious
                confirmation = VolumeConfirmation.NEUTRAL
        elif confirmation_score >= 60:
            if delta_aligned and volume_expanding:
                confirmation = VolumeConfirmation.CONFIRM
            elif delta_aligned or volume_expanding:
                confirmation = VolumeConfirmation.NEUTRAL
            else:
                confirmation = VolumeConfirmation.DIVERGENCE
        elif confirmation_score >= 45:
            if delta_aligned and volume_expanding:
                # Score is mediocre but factors are good - weak confirm
                confirmation = VolumeConfirmation.NEUTRAL
            elif not delta_aligned and volume_expanding:
                # High volume against price = divergence
                confirmation = VolumeConfirmation.DIVERGENCE
            else:
                confirmation = VolumeConfirmation.NEUTRAL
        elif confirmation_score >= 30:
            if not delta_aligned and volume_expanding:
                # High volume pushing against = strong warning
                confirmation = VolumeConfirmation.STRONG_DIVERGENCE
            else:
                confirmation = VolumeConfirmation.DIVERGENCE
        else:
            confirmation = VolumeConfirmation.STRONG_DIVERGENCE

        return VolumeAnalysis(
            confirmation=confirmation,
            rvol=rvol,
            vol_z=vol_z,
            delta_direction=delta_direction,
            delta_confidence=delta_confidence,
            volume_expanding=volume_expanding,
            delta_aligned=delta_aligned,
            confirmation_score=confirmation_score
        )

    # =========================================================================
    # NEW: IMPULSE ANALYSIS
    # =========================================================================

    def _analyze_impulse(self, candle, atr: float) -> ImpulseAnalysis:
        """
        Analyze if a bar is an impulse bar (strong conviction move).

        Uses Candle's pre-calculated fields:
        - range (or range_size property): high - low
        - body (or body_size property): abs(close - open)
        - body_frac: body / range
        - range_vs_atr: range / atr
        - is_strong_bull_bar, is_strong_bear_bar: classification properties
        - buying_pressure: (close - low) / range

        Impulse bars are characterized by:
        - Range >= ATR threshold (1.0 = normal impulse, 1.3 = strong)
        - Large body (conviction)
        - Close near the extreme (buyers/sellers in control)
        """
        o, h, l, c = candle.open, candle.high, candle.low, candle.close

        # Use pre-calculated fields from Candle
        bar_range = getattr(candle, 'range', None) or getattr(candle, 'range_size', None)
        if bar_range is None:
            bar_range = h - l

        body = getattr(candle, 'body', None) or getattr(candle, 'body_size', None)
        if body is None:
            body = abs(c - o)

        # Use range_vs_atr directly if available
        range_vs_atr = getattr(candle, 'range_vs_atr', None)
        if range_vs_atr is None:
            range_vs_atr = bar_range / atr if atr > 1e-9 else 0.0

        # Is this an impulse bar?
        is_impulse = range_vs_atr >= self.config.impulse_threshold
        is_strong_impulse = range_vs_atr >= self.config.strong_impulse_threshold

        # Body vs range - use body_frac if available
        body_vs_range = getattr(candle, 'body_frac', None)
        if body_vs_range is None:
            body_vs_range = body / bar_range if bar_range > 1e-9 else 0.0

        # Direction - can use Candle's classification properties
        is_strong_bull = getattr(candle, 'is_strong_bull_bar', None)
        is_strong_bear = getattr(candle, 'is_strong_bear_bar', None)

        if c > o:
            direction = "bull"
            # Close near high? Use buying_pressure if available
            buying_pressure = getattr(candle, 'buying_pressure', None)
            if buying_pressure is not None:
                closes_near_extreme = buying_pressure >= 0.75
            else:
                closes_near_extreme = (h - c) < (bar_range * 0.25)
        elif c < o:
            direction = "bear"
            # Close near low?
            buying_pressure = getattr(candle, 'buying_pressure', None)
            if buying_pressure is not None:
                closes_near_extreme = buying_pressure <= 0.25
            else:
                closes_near_extreme = (c - l) < (bar_range * 0.25)
        else:
            direction = "neutral"
            closes_near_extreme = False

        # Calculate impulse quality score
        impulse_score = 0.0

        if is_impulse:
            # Base score from range
            impulse_score = 50.0

            # Range bonus
            if is_strong_impulse:
                impulse_score += 20
            elif range_vs_atr >= 1.2:
                impulse_score += 10

            # Body conviction bonus - can use Candle's strong bar properties
            if is_strong_bull or is_strong_bear:
                impulse_score += 15
            elif body_vs_range >= 0.7:
                impulse_score += 15
            elif body_vs_range >= self.config.impulse_body_min:
                impulse_score += 10
            elif body_vs_range < 0.3:
                impulse_score -= 15  # Doji-like impulse = weak

            # Close near extreme bonus
            if closes_near_extreme:
                impulse_score += 10

            impulse_score = max(0, min(100, impulse_score))

        return ImpulseAnalysis(
            is_impulse=is_impulse,
            is_strong_impulse=is_strong_impulse,
            range_vs_atr=range_vs_atr,
            body_vs_range=body_vs_range,
            direction=direction,
            closes_near_extreme=closes_near_extreme,
            impulse_score=impulse_score
        )

    # =========================================================================
    # NEW: EXHAUSTION ANALYSIS
    # =========================================================================

    def _analyze_exhaustion(
            self,
            candle,
            candles: List,
            atr: float,
            is_bullish: bool,
            consecutive_bull: int,
            consecutive_bear: int,
            bars_in_trend: int = 0,
            trend: TrendState = None,
            ema: float = None,
            vwap: float = None
    ) -> ExhaustionAnalysis:
        """
        Analyze exhaustion to avoid chasing extended moves.

        SIMPLE LOGIC:
        Exhaustion = Cumulative ATR of consecutive bars in same direction

        - Cumulative > 4 ATR = HIGH exhaustion
        - Cumulative > 3 ATR = MEDIUM exhaustion
        - Cumulative > 2 ATR = LOW exhaustion

        Count consecutive bars in the same direction (bull or bear),
        sum their ranges in ATR terms.
        """
        close = candle.close

        # Get scores from candle if pre-calculated
        candle_exhaustion_score = getattr(candle, 'exhaustion_score', None) or 0.0
        expansion_score = getattr(candle, 'expansion_score', None) or 0.0

        # Determine direction
        direction = "bull" if is_bullish else "bear"

        # =================================================================
        # COUNT CONSECUTIVE BARS IN SAME DIRECTION & SUM THEIR ATR
        # =================================================================
        consecutive_bars = 0
        cumulative_range_atr = 0.0

        if atr > 1e-9 and len(candles) > 0:
            # Count backwards from current bar
            for i in range(len(candles)):
                bar = candles[-(i + 1)]
                bar_is_bull = bar.close > bar.open
                bar_is_bear = bar.close < bar.open

                # Check if bar matches current direction
                same_direction = (is_bullish and bar_is_bull) or (not is_bullish and bar_is_bear)

                if same_direction:
                    consecutive_bars += 1
                    bar_range = getattr(bar, 'range', None) or (bar.high - bar.low)
                    cumulative_range_atr += bar_range / atr
                else:
                    # Stop counting when direction changes
                    break

        bars_in_move = consecutive_bars

        # =================================================================
        # DETERMINE EXHAUSTION STATE - USE OFA IF AVAILABLE
        # =================================================================
        is_exhausted = False
        is_expanding = False
        chasing_risk = "none"
        exhaustion_score = 0.0

        # Use OFA exhaustion score if available (pre-calculated on candle)
        if candle_exhaustion_score > 0:
            exhaustion_score = candle_exhaustion_score
            if exhaustion_score > 60:
                is_exhausted = True
                chasing_risk = "high"
            elif exhaustion_score > 40:
                chasing_risk = "medium"
            elif exhaustion_score > 25:
                chasing_risk = "low"
        else:
            # Fallback: calculate from cumulative ATR of consecutive bars
            if cumulative_range_atr > 4.5:
                is_exhausted = True
                chasing_risk = "high"
                exhaustion_score = min(100, cumulative_range_atr * 20)
            elif cumulative_range_atr > 4:
                is_exhausted = True
                chasing_risk = "medium"
                exhaustion_score = min(100, cumulative_range_atr * 20)
            elif cumulative_range_atr > 3:
                chasing_risk = "low"
                exhaustion_score = cumulative_range_atr * 15

        # Check if current bar is wide (expanding)
        current_range = getattr(candle, 'range', None) or (candle.high - candle.low)
        if atr > 0 and current_range > atr:
            is_expanding = True

        return ExhaustionAnalysis(
            is_exhausted=is_exhausted,
            is_expanding=is_expanding,
            exhaustion_score=exhaustion_score,
            expansion_score=expansion_score,
            bars_in_move=bars_in_move,
            cumulative_range_atr=cumulative_range_atr,
            direction=direction,
            chasing_risk=chasing_risk
        )

    # =========================================================================
    # NEW: TWO-BAR PATTERN DETECTION
    # =========================================================================

    def _detect_two_bar_pattern(
        self,
        candles: List,
        atr: float,
        support_levels: List[float],
        resistance_levels: List[float]
    ) -> TwoBarAnalysis:
        """
        Detect two-bar consecutive patterns.
        This is where weak_bull + hammer and similar patterns are identified.
        """
        if len(candles) < 2:
            return self._empty_two_bar()

        current = candles[-1]
        prior = candles[-2]

        # Classify both bars
        if len(candles) >= 3:
            prior_prior = candles[-3]
            prior_type, prior_bullish, _ = self._classify_bar(prior, prior_prior, atr)
        else:
            # Simplified classification for prior bar
            prior_type, prior_bullish, _ = self._simple_classify(prior, atr)

        current_type, current_bullish, _ = self._classify_bar(current, prior, atr)

        # Check location
        at_support = self._at_level(current.low, support_levels, atr)
        at_resistance = self._at_level(current.high, resistance_levels, atr)

        # Volume confirmation
        current_vol = self._analyze_volume(current, current_bullish)
        with_volume = current_vol.confirmation in [VolumeConfirmation.STRONG_CONFIRM, VolumeConfirmation.CONFIRM]

        pattern = TwoBarPattern.NONE
        direction = "neutral"
        strength = 0.0
        trigger_price = None
        invalidation_price = None

        # =====================================================================
        # BULLISH TWO-BAR PATTERNS
        # =====================================================================

        # 1. WEAK_BULL + HAMMER (your specific question!)
        #    Weak bull (selling pressure) followed by hammer (buyers defend)
        if prior_type == BarType.WEAK_BULL and current_type == BarType.HAMMER:
            pattern = TwoBarPattern.WEAK_BULL_HAMMER
            direction = "bullish"
            strength = 65.0
            trigger_price = current.high
            invalidation_price = current.low

            if at_support:
                strength += 20
            if with_volume:
                strength += 10

        # 2. BEAR + HAMMER (classic test and reject)
        elif prior_type in [BarType.BEAR, BarType.STRONG_BEAR] and current_type == BarType.HAMMER:
            pattern = TwoBarPattern.BEAR_HAMMER
            direction = "bullish"
            strength = 60.0
            trigger_price = current.high
            invalidation_price = current.low

            if at_support:
                strength += 20
            if with_volume:
                strength += 10

        # 3. FAILED BREAKDOWN (bear bar followed by strong bull reclaim)
        elif (prior_type in [BarType.BEAR, BarType.STRONG_BEAR] and
              current_type in [BarType.STRONG_BULL, BarType.ENGULFING_BULL] and
              current.close > prior.high):
            pattern = TwoBarPattern.FAILED_BREAKDOWN
            direction = "bullish"
            strength = 70.0
            trigger_price = current.close
            invalidation_price = current.low

            if with_volume:
                strength += 15

        # 4. BULL INSIDE BULL (inside bar in bullish context)
        elif (prior_type in [BarType.BULL, BarType.STRONG_BULL] and
              current_type == BarType.INSIDE_BAR and current_bullish):
            pattern = TwoBarPattern.BULL_INSIDE_BULL
            direction = "bullish"
            strength = 55.0
            trigger_price = prior.high
            invalidation_price = prior.low

        # 6. PULLBACK REVERSAL LONG (bear bar(s) then bull signal)
        elif (prior_type in [BarType.BEAR, BarType.WEAK_BEAR] and
              current_type in [BarType.BULL, BarType.STRONG_BULL, BarType.HAMMER, BarType.ENGULFING_BULL]):
            # Check if this is in an uptrend context (would need trend info)
            pattern = TwoBarPattern.PULLBACK_REVERSAL_LONG
            direction = "bullish"
            strength = 55.0
            trigger_price = current.high
            invalidation_price = min(prior.low, current.low)

            if at_support:
                strength += 15
            if with_volume:
                strength += 10

        # =====================================================================
        # BEARISH TWO-BAR PATTERNS
        # =====================================================================

        # 7. WEAK_BEAR + SHOOTING_STAR
        elif prior_type == BarType.WEAK_BEAR and current_type == BarType.SHOOTING_STAR:
            pattern = TwoBarPattern.WEAK_BEAR_SHOOTINGSTAR
            direction = "bearish"
            strength = 65.0
            trigger_price = current.low
            invalidation_price = current.high

            if at_resistance:
                strength += 20
            if with_volume:
                strength += 10

        # 8. BULL + SHOOTING_STAR (classic rejection) - also include HAMMER as prior
        elif prior_type in [BarType.BULL, BarType.STRONG_BULL, BarType.HAMMER] and current_type == BarType.SHOOTING_STAR:
            pattern = TwoBarPattern.BULL_SHOOTINGSTAR
            direction = "bearish"
            strength = 60.0
            trigger_price = current.low
            invalidation_price = current.high

            if at_resistance:
                strength += 20
            if with_volume:
                strength += 10

        # 9. FAILED BREAKOUT (bull bar followed by strong bear rejection)
        elif (prior_type in [BarType.BULL, BarType.STRONG_BULL] and
              current_type in [BarType.STRONG_BEAR, BarType.ENGULFING_BEAR] and
              current.close < prior.low):
            pattern = TwoBarPattern.FAILED_BREAKOUT
            direction = "bearish"
            strength = 70.0
            trigger_price = current.close
            invalidation_price = current.high

            if with_volume:
                strength += 15

        # 10. BEAR INSIDE BEAR (inside bar in bearish context)
        elif (prior_type in [BarType.BEAR, BarType.STRONG_BEAR] and
              current_type == BarType.INSIDE_BAR and not current_bullish):
            pattern = TwoBarPattern.BEAR_INSIDE_BEAR
            direction = "bearish"
            strength = 55.0
            trigger_price = prior.low
            invalidation_price = prior.high

        # 12. PULLBACK REVERSAL SHORT
        elif (prior_type in [BarType.BULL, BarType.WEAK_BULL] and
              current_type in [BarType.BEAR, BarType.STRONG_BEAR, BarType.SHOOTING_STAR, BarType.ENGULFING_BEAR]):
            pattern = TwoBarPattern.PULLBACK_REVERSAL_SHORT
            direction = "bearish"
            strength = 55.0
            trigger_price = current.low
            invalidation_price = max(prior.high, current.high)

            if at_resistance:
                strength += 15
            if with_volume:
                strength += 10

        # =====================================================================
        # CONTINUATION PATTERNS
        # =====================================================================

        # 13. BULL + BULL CONTINUATION
        elif (prior_type in [BarType.BULL, BarType.STRONG_BULL] and
              current_type in [BarType.BULL, BarType.STRONG_BULL]):
            pattern = TwoBarPattern.BULL_BULL_CONTINUATION
            direction = "bullish"
            strength = 50.0 + (10 if current_type == BarType.STRONG_BULL else 0)
            trigger_price = current.high
            invalidation_price = prior.low

        # 14. BEAR + BEAR CONTINUATION
        elif (prior_type in [BarType.BEAR, BarType.STRONG_BEAR] and
              current_type in [BarType.BEAR, BarType.STRONG_BEAR]):
            pattern = TwoBarPattern.BEAR_BEAR_CONTINUATION
            direction = "bearish"
            strength = 50.0 + (10 if current_type == BarType.STRONG_BEAR else 0)
            trigger_price = current.low
            invalidation_price = prior.high

        strength = min(100, strength)

        return TwoBarAnalysis(
            pattern=pattern,
            direction=direction,
            strength=strength,
            first_bar_type=prior_type,
            second_bar_type=current_type,
            trigger_price=trigger_price,
            invalidation_price=invalidation_price,
            at_key_level=at_support or at_resistance,
            with_volume=with_volume
        )

    def _simple_classify(self, candle, atr: float) -> Tuple[BarType, bool, float]:
        """Simple bar classification without prior bar context"""
        o, h, l, c = candle.open, candle.high, candle.low, candle.close

        body = abs(c - o)
        range_size = h - l
        if range_size == 0:
            return BarType.DOJI, True, 0.0

        body_ratio = body / range_size
        is_bullish = c > o

        upper_wick = h - max(o, c)
        lower_wick = min(o, c) - l
        upper_ratio = upper_wick / range_size
        lower_ratio = lower_wick / range_size

        if body_ratio < self.config.doji_body_max:
            return BarType.DOJI, is_bullish, body_ratio
        if lower_ratio > self.config.hammer_wick_min:
            return BarType.HAMMER, is_bullish, body_ratio
        if upper_ratio > self.config.hammer_wick_min:
            return BarType.SHOOTING_STAR, is_bullish, body_ratio
        if is_bullish and upper_ratio >= self.config.weak_bar_upper_wick_min:
            return BarType.WEAK_BULL, is_bullish, body_ratio
        if not is_bullish and lower_ratio >= self.config.weak_bar_upper_wick_min:
            return BarType.WEAK_BEAR, is_bullish, body_ratio
        if body_ratio >= self.config.strong_body_min:
            return BarType.STRONG_BULL if is_bullish else BarType.STRONG_BEAR, is_bullish, body_ratio

        return BarType.BULL if is_bullish else BarType.BEAR, is_bullish, body_ratio

    def _empty_two_bar(self) -> TwoBarAnalysis:
        """Return empty two-bar analysis"""
        return TwoBarAnalysis(
            pattern=TwoBarPattern.NONE,
            direction="neutral",
            strength=0.0,
            first_bar_type=BarType.NEUTRAL,
            second_bar_type=BarType.NEUTRAL,
            trigger_price=None,
            invalidation_price=None,
            at_key_level=False,
            with_volume=False
        )

    def _empty_three_bar(self) -> ThreeBarAnalysis:
        """Return empty three-bar analysis"""
        return ThreeBarAnalysis(
            pattern=ThreeBarPattern.NONE,
            direction="neutral",
            strength=0.0,
            first_bar_type=BarType.NEUTRAL,
            second_bar_type=BarType.NEUTRAL,
            third_bar_type=BarType.NEUTRAL,
            trigger_price=None,
            invalidation_price=None,
            at_key_level=False,
            with_volume=False,
            impulse_present=False
        )

    def _detect_three_bar_pattern(
        self,
        candles: List,
        atr: float,
        support_levels: List[float] = None,
        resistance_levels: List[float] = None
    ) -> ThreeBarAnalysis:
        """
        Detect three-bar patterns in the last 3 candles.

        Patterns detected:
        - Morning/Evening Star (reversal)
        - Three Inside Up/Down (harami confirmation)
        - Three Outside Up/Down (engulfing confirmation)
        - 1-2-3 Reversal Long/Short (structural)
        - Three White Soldiers / Black Crows (continuation)
        - Impulse-Pullback-Signal (continuation)
        - Squeeze Breakout (breakout)
        - Bull/Bear Trap (failed pattern)
        """
        if len(candles) < 3:
            return self._empty_three_bar()

        # Get last 3 bars
        bar1 = candles[-3]  # Oldest
        bar2 = candles[-2]  # Middle
        bar3 = candles[-1]  # Current (newest)

        # Classify each bar
        bar1_type, bar1_bullish, bar1_body_ratio = self._classify_bar_simple(bar1, atr)
        bar2_type, bar2_bullish, bar2_body_ratio = self._classify_bar_simple(bar2, atr)
        bar3_type, bar3_bullish, bar3_body_ratio = self._classify_bar_simple(bar3, atr)

        # Check context
        at_support = self._at_level(bar3.close, support_levels, atr) if support_levels else False
        at_resistance = self._at_level(bar3.close, resistance_levels, atr) if resistance_levels else False

        # Volume confirmation (if available)
        with_volume = False
        if hasattr(bar3, 'rvol_slot_20') and bar3.rvol_slot_20:
            with_volume = bar3.rvol_slot_20 > 1.3

        # Impulse detection
        impulse_present = False
        if hasattr(bar3, 'range_vs_atr') and bar3.range_vs_atr:
            impulse_present = bar3.range_vs_atr >= 1.0
        elif atr > 0:
            bar3_range = bar3.high - bar3.low
            impulse_present = bar3_range >= atr

        # Bar ranges and bodies
        bar1_range = bar1.high - bar1.low
        bar2_range = bar2.high - bar2.low
        bar3_range = bar3.high - bar3.low

        bar1_body = abs(bar1.close - bar1.open)
        bar2_body = abs(bar2.close - bar2.open)
        bar3_body = abs(bar3.close - bar3.open)

        # Initialize result vars
        pattern = ThreeBarPattern.NONE
        direction = "neutral"
        strength = 0.0
        trigger_price = None
        invalidation_price = None
        pivot_high = None
        pivot_low = None

        # =====================================================================
        # MORNING STAR (Bullish Reversal)
        # Bar1: Bear, Bar2: Small body (doji/spinning top), Bar3: Bull
        # Bar3 closes above Bar1 midpoint
        # =====================================================================
        bar1_mid = (bar1.open + bar1.close) / 2
        is_morning_star = (
            not bar1_bullish and                           # Bar1 bearish
            bar2_body_ratio < 0.35 and                     # Bar2 small body
            bar3_bullish and                               # Bar3 bullish
            bar3.close > bar1_mid and                      # Bar3 closes above bar1 mid
            bar3_body > bar1_body * 0.5                    # Bar3 has conviction
        )

        if is_morning_star:
            pattern = ThreeBarPattern.MORNING_STAR
            direction = "bullish"
            strength = 65.0
            trigger_price = bar3.high
            invalidation_price = min(bar1.low, bar2.low, bar3.low)


            if at_support:
                strength += 20
            if with_volume:
                strength += 10
            if impulse_present:
                strength += 10

            return ThreeBarAnalysis(
                pattern=pattern, direction=direction, strength=min(100, strength),
                first_bar_type=bar1_type, second_bar_type=bar2_type, third_bar_type=bar3_type,
                trigger_price=trigger_price, invalidation_price=invalidation_price,
                at_key_level=at_support, with_volume=with_volume,
                impulse_present=impulse_present
            )

        # =====================================================================
        # EVENING STAR (Bearish Reversal)
        # Bar1: Bull, Bar2: Small body, Bar3: Bear
        # Bar3 closes below Bar1 midpoint
        # =====================================================================
        is_evening_star = (
            bar1_bullish and                               # Bar1 bullish
            bar2_body_ratio < 0.35 and                     # Bar2 small body
            not bar3_bullish and                           # Bar3 bearish
            bar3.close < bar1_mid and                      # Bar3 closes below bar1 mid
            bar3_body > bar1_body * 0.5                    # Bar3 has conviction
        )

        if is_evening_star:
            pattern = ThreeBarPattern.EVENING_STAR
            direction = "bearish"
            strength = 65.0
            trigger_price = bar3.low
            invalidation_price = max(bar1.high, bar2.high, bar3.high)


            if at_resistance:
                strength += 20
            if with_volume:
                strength += 10
            if impulse_present:
                strength += 10

            return ThreeBarAnalysis(
                pattern=pattern, direction=direction, strength=min(100, strength),
                first_bar_type=bar1_type, second_bar_type=bar2_type, third_bar_type=bar3_type,
                trigger_price=trigger_price, invalidation_price=invalidation_price,
                 at_key_level=at_resistance, with_volume=with_volume,
                impulse_present=impulse_present
            )

        # =====================================================================
        # THREE INSIDE UP (Harami Confirmation Bullish)
        # Bar1: Bear, Bar2: Inside bull bar, Bar3: Bull closes above Bar1 high
        # =====================================================================
        bar2_inside_bar1 = bar2.high <= bar1.high and bar2.low >= bar1.low

        is_three_inside_up = (
            not bar1_bullish and                           # Bar1 bearish
            bar2_inside_bar1 and                           # Bar2 inside bar1
            bar2_bullish and                               # Bar2 bullish
            bar3_bullish and                               # Bar3 bullish
            bar3.close > bar1.high                         # Bar3 closes above bar1 high
        )

        if is_three_inside_up:
            pattern = ThreeBarPattern.THREE_INSIDE_UP
            direction = "bullish"
            strength = 70.0
            trigger_price = bar3.close
            invalidation_price = bar1.low


            if at_support:
                strength += 15
            if with_volume:
                strength += 10
            if impulse_present:
                strength += 10

            return ThreeBarAnalysis(
                pattern=pattern, direction=direction, strength=min(100, strength),
                first_bar_type=bar1_type, second_bar_type=bar2_type, third_bar_type=bar3_type,
                trigger_price=trigger_price, invalidation_price=invalidation_price,
                at_key_level=at_support, with_volume=with_volume,
                impulse_present=impulse_present
            )

        # =====================================================================
        # THREE INSIDE DOWN (Harami Confirmation Bearish)
        # Bar1: Bull, Bar2: Inside bear bar, Bar3: Bear closes below Bar1 low
        # =====================================================================
        is_three_inside_down = (
            bar1_bullish and                               # Bar1 bullish
            bar2_inside_bar1 and                           # Bar2 inside bar1
            not bar2_bullish and                           # Bar2 bearish
            not bar3_bullish and                           # Bar3 bearish
            bar3.close < bar1.low                          # Bar3 closes below bar1 low
        )

        if is_three_inside_down:
            pattern = ThreeBarPattern.THREE_INSIDE_DOWN
            direction = "bearish"
            strength = 70.0
            trigger_price = bar3.close
            invalidation_price = bar1.high


            if at_resistance:
                strength += 15
            if with_volume:
                strength += 10
            if impulse_present:
                strength += 10

            return ThreeBarAnalysis(
                pattern=pattern, direction=direction, strength=min(100, strength),
                first_bar_type=bar1_type, second_bar_type=bar2_type, third_bar_type=bar3_type,
                trigger_price=trigger_price, invalidation_price=invalidation_price,
                at_key_level=at_resistance, with_volume=with_volume,
                impulse_present=impulse_present
            )

        # =====================================================================
        # THREE OUTSIDE UP (Engulfing Confirmation Bullish)
        # Bar1: Bear, Bar2: Bull Engulfing, Bar3: Bull continuation
        # =====================================================================
        bar2_engulfs_bar1_bull = (
            not bar1_bullish and bar2_bullish and
            bar2.close > bar1.open and bar2.open < bar1.close
        )

        is_three_outside_up = (
            bar2_engulfs_bar1_bull and                     # Bar2 engulfs bar1
            bar3_bullish and                               # Bar3 bullish
            bar3.close > bar2.close                        # Bar3 continues higher
        )

        if is_three_outside_up:
            pattern = ThreeBarPattern.THREE_OUTSIDE_UP
            direction = "bullish"
            strength = 75.0
            trigger_price = bar3.close
            invalidation_price = min(bar1.low, bar2.low)

            if at_support:
                strength += 10
            if with_volume:
                strength += 10
            if impulse_present:
                strength += 10

            return ThreeBarAnalysis(
                pattern=pattern, direction=direction, strength=min(100, strength),
                first_bar_type=bar1_type, second_bar_type=bar2_type, third_bar_type=bar3_type,
                trigger_price=trigger_price, invalidation_price=invalidation_price,
                at_key_level=at_support, with_volume=with_volume,
                impulse_present=impulse_present
            )

        # =====================================================================
        # THREE OUTSIDE DOWN (Engulfing Confirmation Bearish)
        # Bar1: Bull, Bar2: Bear Engulfing, Bar3: Bear continuation
        # =====================================================================
        bar2_engulfs_bar1_bear = (
            bar1_bullish and not bar2_bullish and
            bar2.close < bar1.open and bar2.open > bar1.close
        )

        is_three_outside_down = (
            bar2_engulfs_bar1_bear and                     # Bar2 engulfs bar1
            not bar3_bullish and                           # Bar3 bearish
            bar3.close < bar2.close                        # Bar3 continues lower
        )

        if is_three_outside_down:
            pattern = ThreeBarPattern.THREE_OUTSIDE_DOWN
            direction = "bearish"
            strength = 75.0
            trigger_price = bar3.close
            invalidation_price = max(bar1.high, bar2.high)

            if at_resistance:
                strength += 10
            if with_volume:
                strength += 10
            if impulse_present:
                strength += 10

            return ThreeBarAnalysis(
                pattern=pattern, direction=direction, strength=min(100, strength),
                first_bar_type=bar1_type, second_bar_type=bar2_type, third_bar_type=bar3_type,
                trigger_price=trigger_price, invalidation_price=invalidation_price,
                at_key_level=at_resistance, with_volume=with_volume,
                impulse_present=impulse_present
            )

        # =====================================================================
        # 1-2-3 REVERSAL LONG
        # Bar1: Makes a lower low (swing low) - should NOT be a strong bull
        # Bar2: Higher low (fails to make new low)
        # Bar3: Breaks above Bar2 high
        # NOTE: Excludes continuation patterns where all bars are strong bulls
        # =====================================================================

        # Bar1 should be a swing low, not a continuation bar
        # A true 1-2-3 reversal has bar1 as neutral/bearish, not strong bull
        bar1_is_continuation = bar1_bullish and bar1_body_ratio > 0.5

        is_123_long = (
            bar1.low < bar2.low and                        # Bar1 lower than bar2 (bar1 = swing low)
            bar2.low < bar1.high and                       # Bar2 higher low
            bar3.close > bar2.high and                     # Bar3 breaks bar2 high
            bar3_bullish and                               # Bar3 is bullish
            not bar1_is_continuation                       # Bar1 is NOT a strong bull (exclude continuation)
        )

        if is_123_long:
            pattern = ThreeBarPattern.ONE_TWO_THREE_LONG
            direction = "bullish"
            strength = 70.0
            trigger_price = bar2.high
            invalidation_price = bar1.low
            pivot_low = bar1.low


            if at_support:
                strength += 15
            if with_volume:
                strength += 10
            if impulse_present:
                strength += 10

            return ThreeBarAnalysis(
                pattern=pattern, direction=direction, strength=min(100, strength),
                first_bar_type=bar1_type, second_bar_type=bar2_type, third_bar_type=bar3_type,
                trigger_price=trigger_price, invalidation_price=invalidation_price,
                at_key_level=at_support, with_volume=with_volume,
                impulse_present=impulse_present, pivot_low=pivot_low
            )

        # =====================================================================
        # 1-2-3 REVERSAL SHORT
        # Bar1: Makes a higher high (swing high) - should NOT be a strong bear
        # Bar2: Lower high (fails to make new high)
        # Bar3: Breaks below Bar2 low
        # NOTE: Excludes continuation patterns where all bars are strong bears
        # =====================================================================

        # Bar1 should be a swing high, not a continuation bar
        bar1_is_bear_continuation = (not bar1_bullish) and bar1_body_ratio > 0.5

        is_123_short = (
            bar1.high > bar2.high and                      # Bar1 higher than bar2 (bar1 = swing high)
            bar2.high > bar1.low and                       # Bar2 lower high
            bar3.close < bar2.low and                      # Bar3 breaks bar2 low
            not bar3_bullish and                           # Bar3 is bearish
            not bar1_is_bear_continuation                  # Bar1 is NOT a strong bear (exclude continuation)
        )

        if is_123_short:
            pattern = ThreeBarPattern.ONE_TWO_THREE_SHORT
            direction = "bearish"
            strength = 70.0
            trigger_price = bar2.low
            invalidation_price = bar1.high
            pivot_high = bar1.high


            if at_resistance:
                strength += 15
            if with_volume:
                strength += 10
            if impulse_present:
                strength += 10

            return ThreeBarAnalysis(
                pattern=pattern, direction=direction, strength=min(100, strength),
                first_bar_type=bar1_type, second_bar_type=bar2_type, third_bar_type=bar3_type,
                trigger_price=trigger_price, invalidation_price=invalidation_price,
                at_key_level=at_resistance, with_volume=with_volume,
                impulse_present=impulse_present, pivot_high=pivot_high
            )

        # =====================================================================
        # THREE WHITE SOLDIERS (Strong Bullish Continuation)
        # Three consecutive bull bars, each closing higher
        # Each bar opens within prior bar's body
        # =====================================================================
        is_three_soldiers = (
            bar1_bullish and bar2_bullish and bar3_bullish and
            bar2.close > bar1.close and bar3.close > bar2.close and  # Each higher close
            bar2.open >= bar1.close * 0.97 and bar2.open <= bar1.close * 1.03 and  # Opens near prior close
            bar3.open >= bar2.close * 0.97 and bar3.open <= bar2.close * 1.03 and
            bar1_body_ratio > 0.5 and bar2_body_ratio > 0.5 and bar3_body_ratio > 0.5  # Solid bodies
        )

        if is_three_soldiers:
            pattern = ThreeBarPattern.THREE_WHITE_SOLDIERS
            direction = "bullish"
            strength = 80.0
            trigger_price = bar3.close
            invalidation_price = bar1.low

            if with_volume:
                strength += 10

            return ThreeBarAnalysis(
                pattern=pattern, direction=direction, strength=min(100, strength),
                first_bar_type=bar1_type, second_bar_type=bar2_type, third_bar_type=bar3_type,
                trigger_price=trigger_price, invalidation_price=invalidation_price,
                at_key_level=False, with_volume=with_volume,
                impulse_present=impulse_present
            )

        # =====================================================================
        # THREE BLACK CROWS (Strong Bearish Continuation)
        # Three consecutive bear bars, each closing lower
        # =====================================================================
        is_three_crows = (
            not bar1_bullish and not bar2_bullish and not bar3_bullish and
            bar2.close < bar1.close and bar3.close < bar2.close and  # Each lower close
            bar2.open <= bar1.close * 1.03 and bar2.open >= bar1.close * 0.97 and
            bar3.open <= bar2.close * 1.03 and bar3.open >= bar2.close * 0.97 and
            bar1_body_ratio > 0.5 and bar2_body_ratio > 0.5 and bar3_body_ratio > 0.5
        )

        if is_three_crows:
            pattern = ThreeBarPattern.THREE_BLACK_CROWS
            direction = "bearish"
            strength = 80.0
            trigger_price = bar3.close
            invalidation_price = bar1.high

            if with_volume:
                strength += 10

            return ThreeBarAnalysis(
                pattern=pattern, direction=direction, strength=min(100, strength),
                first_bar_type=bar1_type, second_bar_type=bar2_type, third_bar_type=bar3_type,
                trigger_price=trigger_price, invalidation_price=invalidation_price,
                at_key_level=False, with_volume=with_volume,
                impulse_present=impulse_present
            )

        # =====================================================================
        # IMPULSE-PULLBACK-SIGNAL LONG
        # Bar1: Bull impulse (large range)
        # Bar2: Pullback (bear or inside bar, smaller)
        # Bar3: Bull signal bar
        # =====================================================================
        bar1_is_impulse = bar1_range >= atr * 0.9 if atr > 0 else False
        bar2_is_pullback = bar2_range < bar1_range * 0.7

        is_impulse_pullback_long = (
            bar1_bullish and bar1_is_impulse and           # Bar1 bull impulse
            (not bar2_bullish or bar2_is_pullback) and     # Bar2 is pullback
            bar3_bullish and                               # Bar3 bull signal
            bar3.close > bar2.high                         # Bar3 reclaims
        )

        if is_impulse_pullback_long:
            pattern = ThreeBarPattern.IMPULSE_PULLBACK_LONG
            direction = "bullish"
            strength = 70.0
            trigger_price = bar2.high
            invalidation_price = min(bar2.low, bar3.low)

            if at_support:
                strength += 10
            if with_volume:
                strength += 10
            if impulse_present:
                strength += 10

            return ThreeBarAnalysis(
                pattern=pattern, direction=direction, strength=min(100, strength),
                first_bar_type=bar1_type, second_bar_type=bar2_type, third_bar_type=bar3_type,
                trigger_price=trigger_price, invalidation_price=invalidation_price,
                at_key_level=at_support, with_volume=with_volume,
                impulse_present=True
            )

        # =====================================================================
        # IMPULSE-PULLBACK-SIGNAL SHORT
        # Bar1: Bear impulse
        # Bar2: Pullback (bull or inside)
        # Bar3: Bear signal bar
        # =====================================================================
        is_impulse_pullback_short = (
            not bar1_bullish and bar1_is_impulse and       # Bar1 bear impulse
            (bar2_bullish or bar2_is_pullback) and         # Bar2 is pullback
            not bar3_bullish and                           # Bar3 bear signal
            bar3.close < bar2.low                          # Bar3 breaks down
        )

        if is_impulse_pullback_short:
            pattern = ThreeBarPattern.IMPULSE_PULLBACK_SHORT
            direction = "bearish"
            strength = 70.0
            trigger_price = bar2.low
            invalidation_price = max(bar2.high, bar3.high)


            if at_resistance:
                strength += 10
            if with_volume:
                strength += 10
            if impulse_present:
                strength += 10

            return ThreeBarAnalysis(
                pattern=pattern, direction=direction, strength=min(100, strength),
                first_bar_type=bar1_type, second_bar_type=bar2_type, third_bar_type=bar3_type,
                trigger_price=trigger_price, invalidation_price=invalidation_price,
                at_key_level=at_resistance, with_volume=with_volume,
                impulse_present=True
            )

        # =====================================================================
        # BULL TRAP
        # Bar1: Bull, Bar2: Bull (continuation expected), Bar3: Strong Bear (fails)
        # =====================================================================
        is_bull_trap = (
            bar1_bullish and bar2_bullish and              # Two bulls
            not bar3_bullish and                           # Bar3 bear
            bar3.close < bar1.low and                      # Bar3 closes below bar1 low
            bar3_body > bar2_body                          # Bar3 has conviction
        )

        if is_bull_trap:
            pattern = ThreeBarPattern.BULL_TRAP
            direction = "bearish"
            strength = 75.0
            trigger_price = bar3.close
            invalidation_price = bar2.high

            if at_resistance:
                strength += 15
            if with_volume:
                strength += 10

            return ThreeBarAnalysis(
                pattern=pattern, direction=direction, strength=min(100, strength),
                first_bar_type=bar1_type, second_bar_type=bar2_type, third_bar_type=bar3_type,
                trigger_price=trigger_price, invalidation_price=invalidation_price,
                at_key_level=at_resistance, with_volume=with_volume,
                impulse_present=impulse_present
            )

        # =====================================================================
        # BEAR TRAP
        # Bar1: Bear, Bar2: Bear, Bar3: Strong Bull reclaims
        # =====================================================================
        is_bear_trap = (
            not bar1_bullish and not bar2_bullish and      # Two bears
            bar3_bullish and                               # Bar3 bull
            bar3.close > bar1.high and                     # Bar3 closes above bar1 high
            bar3_body > bar2_body                          # Bar3 has conviction
        )

        if is_bear_trap:
            pattern = ThreeBarPattern.BEAR_TRAP
            direction = "bullish"
            strength = 75.0
            trigger_price = bar3.close
            invalidation_price = bar2.low

            if at_support:
                strength += 15
            if with_volume:
                strength += 10

            return ThreeBarAnalysis(
                pattern=pattern, direction=direction, strength=min(100, strength),
                first_bar_type=bar1_type, second_bar_type=bar2_type, third_bar_type=bar3_type,
                trigger_price=trigger_price, invalidation_price=invalidation_price,
                at_key_level=at_support, with_volume=with_volume,
                impulse_present=impulse_present
            )

        # =====================================================================
        # SQUEEZE BREAKOUT LONG
        # Bar1: Narrow, Bar2: Narrow, Bar3: Bull breakout
        # =====================================================================
        bar1_narrow = bar1_range < atr * 0.7 if atr > 0 else False
        bar2_narrow = bar2_range < atr * 0.7 if atr > 0 else False
        bar3_breakout = bar3_range > atr and bar3_bullish if atr > 0 else False

        is_squeeze_breakout_long = (
            bar1_narrow and bar2_narrow and                # Squeeze forming
            bar3_breakout and                              # Breakout
            bar3.close > max(bar1.high, bar2.high)         # Breaks above
        )

        if is_squeeze_breakout_long:
            pattern = ThreeBarPattern.SQUEEZE_BREAKOUT_LONG
            direction = "bullish"
            strength = 70.0
            trigger_price = bar3.close
            invalidation_price = min(bar1.low, bar2.low, bar3.low)

            if with_volume:
                strength += 15
            if impulse_present:
                strength += 10

            return ThreeBarAnalysis(
                pattern=pattern, direction=direction, strength=min(100, strength),
                first_bar_type=bar1_type, second_bar_type=bar2_type, third_bar_type=bar3_type,
                trigger_price=trigger_price, invalidation_price=invalidation_price,
                at_key_level=False, with_volume=with_volume,
                impulse_present=impulse_present
            )

        # =====================================================================
        # SQUEEZE BREAKOUT SHORT
        # =====================================================================
        bar3_breakout_short = bar3_range > atr and not bar3_bullish if atr > 0 else False

        is_squeeze_breakout_short = (
            bar1_narrow and bar2_narrow and
            bar3_breakout_short and
            bar3.close < min(bar1.low, bar2.low)
        )

        if is_squeeze_breakout_short:
            pattern = ThreeBarPattern.SQUEEZE_BREAKOUT_SHORT
            direction = "bearish"
            strength = 70.0
            trigger_price = bar3.close
            invalidation_price = max(bar1.high, bar2.high, bar3.high)

            if with_volume:
                strength += 15
            if impulse_present:
                strength += 10

            return ThreeBarAnalysis(
                pattern=pattern, direction=direction, strength=min(100, strength),
                first_bar_type=bar1_type, second_bar_type=bar2_type, third_bar_type=bar3_type,
                trigger_price=trigger_price, invalidation_price=invalidation_price,
                at_key_level=False, with_volume=with_volume,
                impulse_present=impulse_present
            )

        # No pattern found
        return self._empty_three_bar()

    def _classify_bar_simple(self, candle, atr: float) -> Tuple[BarType, bool, float]:
        """Simple bar classification for pattern detection (without prior bar)"""
        o, h, l, c = candle.open, candle.high, candle.low, candle.close

        body = abs(c - o)
        range_size = h - l
        if range_size == 0:
            return BarType.DOJI, True, 0.0

        body_ratio = body / range_size
        is_bullish = c > o

        upper_wick = h - max(o, c)
        lower_wick = min(o, c) - l
        upper_ratio = upper_wick / range_size
        lower_ratio = lower_wick / range_size

        # Simple classification
        if body_ratio < self.config.doji_body_max:
            return BarType.DOJI, is_bullish, body_ratio
        if lower_ratio > self.config.hammer_wick_min:
            return BarType.HAMMER, is_bullish, body_ratio
        if upper_ratio > self.config.hammer_wick_min:
            return BarType.SHOOTING_STAR, is_bullish, body_ratio
        if body_ratio >= self.config.strong_body_min:
            return BarType.STRONG_BULL if is_bullish else BarType.STRONG_BEAR, is_bullish, body_ratio

        return BarType.BULL if is_bullish else BarType.BEAR, is_bullish, body_ratio

    # =========================================================================
    # SETUP DETECTION (ENHANCED)
    # =========================================================================

    def _detect_setup(
        self,
        bar_type: BarType,
        trend: TrendState,
        bars_in_trend: int,
        at_support: bool,
        at_resistance: bool,
        at_vwap: bool,
        candles: List,
        consecutive_bull: int,
        consecutive_bear: int,
        two_bar_pattern: TwoBarAnalysis = None,
        volume_analysis: VolumeAnalysis = None,
        impulse_analysis: ImpulseAnalysis = None,
        location_analysis: LocationAnalysis = None,
        three_bar_pattern: ThreeBarAnalysis = None  # NEW
    ) -> Tuple[SetupType, float]:
        """Detect if there's a tradeable setup - now considers two-bar and three-bar patterns, volume, impulse, and location"""

        quality = 50.0

        # Calculate impulse bonus
        impulse_bonus = 0
        if impulse_analysis and impulse_analysis.is_impulse:
            impulse_bonus = 15 if impulse_analysis.is_strong_impulse else 10

        # =================================================================
        # LOCATION-BASED ADJUSTMENTS
        # =================================================================
        # Long setups at resistance = penalize (unless broke through)
        # Short setups at support = penalize (unless broke through)
        # Breaking through = bonus

        long_location_penalty = 0
        short_location_penalty = 0
        long_breakout_bonus = 0
        short_breakout_bonus = 0

        if location_analysis:
            # Long at resistance = bad (likely to get rejected)
            if location_analysis.at_resistance and not location_analysis.broke_resistance:
                long_location_penalty = 20
            elif location_analysis.resistance_overhead:
                long_location_penalty = 10  # Resistance nearby overhead

            # Short at support = bad (likely to bounce)
            if location_analysis.at_support and not location_analysis.broke_support:
                short_location_penalty = 20
            elif location_analysis.support_below:
                short_location_penalty = 10  # Support nearby below

            # Broke resistance = bullish breakout bonus
            if location_analysis.broke_resistance:
                long_breakout_bonus = 15

            # Broke support = bearish breakout bonus
            if location_analysis.broke_support:
                short_breakout_bonus = 15

        # =====================================================================
        # NEW: TWO-BAR PATTERN SETUPS (highest priority)
        # =====================================================================

        if two_bar_pattern and two_bar_pattern.pattern != TwoBarPattern.NONE:
            # Bullish two-bar patterns
            if two_bar_pattern.direction == "bullish":
                # Skip counter-trend bullish patterns in downtrend (unless at key support)
                # Use bars_in_trend because consecutive_bear is already reset to 0 on current bullish bar
                if trend in [TrendState.DOWN, TrendState.STRONG_DOWN] and bars_in_trend >= 3:
                    if not at_support:
                        pass  # Skip - don't generate setup
                    else:
                        if two_bar_pattern.pattern in [TwoBarPattern.WEAK_BULL_HAMMER,
                                                        TwoBarPattern.BEAR_HAMMER]:
                            quality = two_bar_pattern.strength
                            if volume_analysis and volume_analysis.confirmation in [VolumeConfirmation.STRONG_CONFIRM, VolumeConfirmation.CONFIRM]:
                                quality += 10
                            if impulse_analysis and impulse_analysis.is_impulse:
                                quality += impulse_bonus
                            quality = quality - long_location_penalty + long_breakout_bonus
                            return SetupType.TWO_BAR_REVERSAL_LONG, min(100, max(0, quality))
                else:
                    if two_bar_pattern.pattern in [TwoBarPattern.WEAK_BULL_HAMMER,
                                                    TwoBarPattern.BEAR_HAMMER]:
                        quality = two_bar_pattern.strength
                        if volume_analysis and volume_analysis.confirmation in [VolumeConfirmation.STRONG_CONFIRM, VolumeConfirmation.CONFIRM]:
                            quality += 10
                        if impulse_analysis and impulse_analysis.is_impulse:
                            quality += impulse_bonus
                        quality = quality - long_location_penalty + long_breakout_bonus
                        return SetupType.TWO_BAR_REVERSAL_LONG, min(100, max(0, quality))

                    elif two_bar_pattern.pattern == TwoBarPattern.FAILED_BREAKDOWN:
                        quality = two_bar_pattern.strength + 10 + impulse_bonus - long_location_penalty + long_breakout_bonus
                        return SetupType.REVERSAL_LONG, min(100, max(0, quality))

                    elif two_bar_pattern.pattern == TwoBarPattern.PULLBACK_REVERSAL_LONG:
                        if trend in [TrendState.UP, TrendState.STRONG_UP, TrendState.PULLBACK_IN_UP]:
                            quality = two_bar_pattern.strength + 15 + impulse_bonus - long_location_penalty + long_breakout_bonus
                            return SetupType.PULLBACK_LONG, min(100, max(0, quality))

            # Bearish two-bar patterns
            elif two_bar_pattern.direction == "bearish":
                # Skip counter-trend bearish patterns in uptrend (unless at key resistance)
                # Use bars_in_trend because consecutive_bull is already reset to 0 on current bearish bar
                if trend in [TrendState.UP, TrendState.STRONG_UP] and bars_in_trend >= 3:
                    if not at_resistance:
                        pass  # Skip - don't generate counter-trend setup in uptrend
                    else:
                        if two_bar_pattern.pattern in [TwoBarPattern.WEAK_BEAR_SHOOTINGSTAR,
                                                        TwoBarPattern.BULL_SHOOTINGSTAR]:
                            quality = two_bar_pattern.strength
                            if volume_analysis and volume_analysis.confirmation in [VolumeConfirmation.STRONG_CONFIRM, VolumeConfirmation.CONFIRM]:
                                quality += 10
                            if impulse_analysis and impulse_analysis.is_impulse:
                                quality += impulse_bonus
                            quality = quality - short_location_penalty + short_breakout_bonus
                            return SetupType.TWO_BAR_REVERSAL_SHORT, min(100, max(0, quality))
                else:
                    if two_bar_pattern.pattern in [TwoBarPattern.WEAK_BEAR_SHOOTINGSTAR,
                                                    TwoBarPattern.BULL_SHOOTINGSTAR]:
                        quality = two_bar_pattern.strength
                        if volume_analysis and volume_analysis.confirmation in [VolumeConfirmation.STRONG_CONFIRM, VolumeConfirmation.CONFIRM]:
                            quality += 10
                        if impulse_analysis and impulse_analysis.is_impulse:
                            quality += impulse_bonus
                        quality = quality - short_location_penalty + short_breakout_bonus
                        return SetupType.TWO_BAR_REVERSAL_SHORT, min(100, max(0, quality))

                    elif two_bar_pattern.pattern == TwoBarPattern.FAILED_BREAKOUT:
                        quality = two_bar_pattern.strength + 10 + impulse_bonus - short_location_penalty + short_breakout_bonus
                        return SetupType.REVERSAL_SHORT, min(100, max(0, quality))

                    elif two_bar_pattern.pattern == TwoBarPattern.PULLBACK_REVERSAL_SHORT:
                        if trend in [TrendState.DOWN, TrendState.STRONG_DOWN, TrendState.PULLBACK_IN_DOWN]:
                            quality = two_bar_pattern.strength + 15 - short_location_penalty + short_breakout_bonus
                            return SetupType.PULLBACK_SHORT, min(100, max(0, quality))

        # =====================================================================
        # THREE-BAR PATTERN SETUPS (high priority - more confirmation)
        # =====================================================================

        if three_bar_pattern and three_bar_pattern.pattern != ThreeBarPattern.NONE:
            # Bullish three-bar reversal patterns
            if three_bar_pattern.direction == "bullish":
                if three_bar_pattern.pattern in [
                    ThreeBarPattern.MORNING_STAR,
                    ThreeBarPattern.THREE_INSIDE_UP,
                    ThreeBarPattern.THREE_OUTSIDE_UP,
                    ThreeBarPattern.ONE_TWO_THREE_LONG,
                    ThreeBarPattern.BEAR_TRAP
                ]:
                    quality = three_bar_pattern.strength
                    if volume_analysis and volume_analysis.confirmation in [VolumeConfirmation.STRONG_CONFIRM, VolumeConfirmation.CONFIRM]:
                        quality += 10
                    if impulse_analysis and impulse_analysis.is_impulse:
                        quality += impulse_bonus
                    quality = quality - long_location_penalty + long_breakout_bonus
                    return SetupType.REVERSAL_LONG, min(100, max(0, quality))

                # Bullish continuation/breakout patterns
                elif three_bar_pattern.pattern in [
                    ThreeBarPattern.THREE_WHITE_SOLDIERS,
                    ThreeBarPattern.IMPULSE_PULLBACK_LONG
                ]:
                    quality = three_bar_pattern.strength
                    if volume_analysis and volume_analysis.confirmation in [VolumeConfirmation.STRONG_CONFIRM, VolumeConfirmation.CONFIRM]:
                        quality += 10
                    quality = quality - long_location_penalty + long_breakout_bonus
                    return SetupType.PULLBACK_LONG, min(100, max(0, quality))

                elif three_bar_pattern.pattern == ThreeBarPattern.SQUEEZE_BREAKOUT_LONG:
                    quality = three_bar_pattern.strength
                    if volume_analysis and volume_analysis.confirmation in [VolumeConfirmation.STRONG_CONFIRM, VolumeConfirmation.CONFIRM]:
                        quality += 15  # Volume especially important for breakouts
                    quality = quality - long_location_penalty + long_breakout_bonus
                    return SetupType.BREAKOUT_LONG, min(100, max(0, quality))

            # Bearish three-bar reversal patterns
            elif three_bar_pattern.direction == "bearish":
                if three_bar_pattern.pattern in [
                    ThreeBarPattern.EVENING_STAR,
                    ThreeBarPattern.THREE_INSIDE_DOWN,
                    ThreeBarPattern.THREE_OUTSIDE_DOWN,
                    ThreeBarPattern.ONE_TWO_THREE_SHORT,
                    ThreeBarPattern.BULL_TRAP
                ]:
                    quality = three_bar_pattern.strength
                    if volume_analysis and volume_analysis.confirmation in [VolumeConfirmation.STRONG_CONFIRM, VolumeConfirmation.CONFIRM]:
                        quality += 10
                    if impulse_analysis and impulse_analysis.is_impulse:
                        quality += impulse_bonus
                    quality = quality - short_location_penalty + short_breakout_bonus
                    return SetupType.REVERSAL_SHORT, min(100, max(0, quality))

                # Bearish continuation/breakout patterns
                elif three_bar_pattern.pattern in [
                    ThreeBarPattern.THREE_BLACK_CROWS,
                    ThreeBarPattern.IMPULSE_PULLBACK_SHORT
                ]:
                    quality = three_bar_pattern.strength
                    if volume_analysis and volume_analysis.confirmation in [VolumeConfirmation.STRONG_CONFIRM, VolumeConfirmation.CONFIRM]:
                        quality += 10
                    quality = quality - short_location_penalty + short_breakout_bonus
                    return SetupType.PULLBACK_SHORT, min(100, max(0, quality))

                elif three_bar_pattern.pattern == ThreeBarPattern.SQUEEZE_BREAKOUT_SHORT:
                    quality = three_bar_pattern.strength
                    if volume_analysis and volume_analysis.confirmation in [VolumeConfirmation.STRONG_CONFIRM, VolumeConfirmation.CONFIRM]:
                        quality += 15
                    quality = quality - short_location_penalty + short_breakout_bonus
                    return SetupType.BREAKOUT_SHORT, min(100, max(0, quality))

        # =====================================================================
        # ORIGINAL SINGLE-BAR SETUPS (with volume enhancement)
        # =====================================================================

        # Volume quality bonus
        vol_bonus = 0
        if volume_analysis:
            if volume_analysis.confirmation == VolumeConfirmation.STRONG_CONFIRM:
                vol_bonus = 15
            elif volume_analysis.confirmation == VolumeConfirmation.CONFIRM:
                vol_bonus = 10
            elif volume_analysis.confirmation == VolumeConfirmation.DIVERGENCE:
                vol_bonus = -10
            elif volume_analysis.confirmation == VolumeConfirmation.STRONG_DIVERGENCE:
                vol_bonus = -20

        # ENGULFING BULL
        if bar_type == BarType.ENGULFING_BULL:
            if at_support:
                q = quality + 35 + vol_bonus - long_location_penalty + long_breakout_bonus
                return SetupType.REVERSAL_LONG, min(100, max(0, q))
            elif trend in [TrendState.PULLBACK_IN_UP, TrendState.UP]:
                q = quality + 30 + vol_bonus - long_location_penalty + long_breakout_bonus
                return SetupType.PULLBACK_LONG, min(100, max(0, q))
            else:
                q = quality + 20 + vol_bonus - long_location_penalty + long_breakout_bonus
                return SetupType.REVERSAL_LONG, min(100, max(0, q))

        # ENGULFING BEAR
        if bar_type == BarType.ENGULFING_BEAR:
            if at_resistance:
                q = quality + 35 + vol_bonus - short_location_penalty + short_breakout_bonus
                return SetupType.REVERSAL_SHORT, min(100, max(0, q))
            elif trend in [TrendState.PULLBACK_IN_DOWN, TrendState.DOWN]:
                q = quality + 30 + vol_bonus - short_location_penalty + short_breakout_bonus
                return SetupType.PULLBACK_SHORT, min(100, max(0, q))
            else:
                q = quality + 20 + vol_bonus - short_location_penalty + short_breakout_bonus
                return SetupType.REVERSAL_SHORT, min(100, max(0, q))

        # Pullback long
        if trend in [TrendState.PULLBACK_IN_UP, TrendState.UP]:
            if bar_type in [BarType.HAMMER, BarType.INSIDE_BAR, BarType.BULL]:
                if at_support or at_vwap:
                    quality += self.config.at_level_bonus
                    q = quality + 20 + vol_bonus - long_location_penalty + long_breakout_bonus
                    return SetupType.PULLBACK_LONG, min(100, max(0, q))
                q = quality + vol_bonus - long_location_penalty + long_breakout_bonus
                return SetupType.PULLBACK_LONG, min(100, max(0, q))

        # Pullback short
        if trend in [TrendState.PULLBACK_IN_DOWN, TrendState.DOWN]:
            if bar_type in [BarType.SHOOTING_STAR, BarType.INSIDE_BAR, BarType.BEAR]:
                if at_resistance:
                    quality += self.config.at_level_bonus
                    q = quality + 20 + vol_bonus - short_location_penalty + short_breakout_bonus
                    return SetupType.PULLBACK_SHORT, min(100, max(0, q))
                q = quality + vol_bonus - short_location_penalty + short_breakout_bonus
                return SetupType.PULLBACK_SHORT, min(100, max(0, q))

        # Inside bar setup
        if bar_type == BarType.INSIDE_BAR:
            if trend in [TrendState.UP, TrendState.STRONG_UP]:
                q = quality + 10 + vol_bonus - long_location_penalty + long_breakout_bonus
                return SetupType.INSIDE_BAR_LONG, min(100, max(0, q))
            elif trend in [TrendState.DOWN, TrendState.STRONG_DOWN]:
                q = quality + 10 + vol_bonus - short_location_penalty + short_breakout_bonus
                return SetupType.INSIDE_BAR_SHORT, min(100, max(0, q))

        # Reversal long: at support with hammer
        if bar_type == BarType.HAMMER and at_support:
            q = quality + 25 + vol_bonus - long_location_penalty + long_breakout_bonus
            return SetupType.REVERSAL_LONG, min(100, max(0, q))

        # Reversal short: at resistance with shooting star
        if bar_type == BarType.SHOOTING_STAR and at_resistance:
            q = quality + 25 + vol_bonus - short_location_penalty + short_breakout_bonus
            return SetupType.REVERSAL_SHORT, min(100, max(0, q))

        # Breakout: strong bar after consolidation
        if bar_type in [BarType.STRONG_BULL, BarType.WIDE_RANGE] and trend == TrendState.RANGE:
            if candles[-1].close > candles[-1].open:
                q = quality + 15 + vol_bonus - long_location_penalty + long_breakout_bonus
                return SetupType.BREAKOUT_LONG, min(100, max(0, q))

        if bar_type in [BarType.STRONG_BEAR, BarType.WIDE_RANGE] and trend == TrendState.RANGE:
            if candles[-1].close < candles[-1].open:
                q = quality + 15 + vol_bonus - short_location_penalty + short_breakout_bonus
                return SetupType.BREAKOUT_SHORT, min(100, max(0, q))

        return SetupType.NONE, 0.0

    # =========================================================================
    # SIGNAL STRENGTH ASSESSMENT
    # =========================================================================

    def _assess_signal_strength(
            self,
            direction: str,  # "long" or "short"
            bar_type: BarType,
            candles: List,
            atr: float,
            impulse_analysis: ImpulseAnalysis,
            volume_analysis: VolumeAnalysis,
            two_bar_pattern: TwoBarAnalysis,
            three_bar_pattern: ThreeBarAnalysis,
            location_analysis: LocationAnalysis,
            at_support: bool,
            at_resistance: bool
    ) -> Tuple[SignalStrength, float, str]:
        """
        Assess signal strength based on confirmation factors.

        Returns:
            (SignalStrength, confidence 0-100, reason string)

        STRONG SIGNAL requires AT LEAST ONE of:
        - Two consecutive strong bars in direction
        - Three-bar pattern + volume confirm
        - Strong bar + impulse + volume (all three)
        - Engulfing at key level + volume
        - Failed breakdown/breakout (two-bar) + impulse

        MODERATE SIGNAL:
        - Single strong bar + impulse (no volume)
        - Single strong bar + volume (no impulse)
        - Hammer/shooting star at key level + volume
        - Two-bar pattern without all confirmations
        - Close breaks prior high/low with volume

        WEAK SIGNAL:
        - Single bar without confirmation
        - Setup at opposing level (long at resistance, short at support)
        - Low volume + no impulse
        - Doji/inside bar (needs breakout)
        """
        # EXTRACT CONFIRMATION FLAGS
        has_impulse = impulse_analysis and impulse_analysis.is_impulse
        has_strong_impulse = impulse_analysis and impulse_analysis.is_strong_impulse

        has_volume = volume_analysis and volume_analysis.confirmation in [
            VolumeConfirmation.STRONG_CONFIRM, VolumeConfirmation.CONFIRM
        ]
        has_strong_volume = volume_analysis and volume_analysis.confirmation == VolumeConfirmation.STRONG_CONFIRM
        has_divergence = volume_analysis and volume_analysis.confirmation in [
            VolumeConfirmation.DIVERGENCE, VolumeConfirmation.STRONG_DIVERGENCE
        ]

        has_two_bar = two_bar_pattern and two_bar_pattern.pattern != TwoBarPattern.NONE
        two_bar_aligned = has_two_bar and (
            (direction == "long" and two_bar_pattern.direction == "bullish") or
            (direction == "short" and two_bar_pattern.direction == "bearish")
        )

        has_three_bar = three_bar_pattern and three_bar_pattern.pattern != ThreeBarPattern.NONE
        three_bar_aligned = has_three_bar and (
            (direction == "long" and three_bar_pattern.direction == "bullish") or
            (direction == "short" and three_bar_pattern.direction == "bearish")
        )

        at_key_level = (direction == "long" and at_support) or (direction == "short" and at_resistance)
        at_opposing_level = (direction == "long" and at_resistance) or (direction == "short" and at_support)

        broke_through = False
        if location_analysis:
            if direction == "long" and location_analysis.broke_resistance:
                broke_through = True
            elif direction == "short" and location_analysis.broke_support:
                broke_through = True

        # Bar type checks
        if direction == "long":
            is_strong_bar = bar_type in [BarType.STRONG_BULL, BarType.ENGULFING_BULL]
            is_signal_bar = bar_type in [BarType.STRONG_BULL, BarType.ENGULFING_BULL, BarType.HAMMER, BarType.BULL]
            is_reversal_bar = bar_type == BarType.HAMMER
            is_engulfing = bar_type == BarType.ENGULFING_BULL
        else:
            is_strong_bar = bar_type in [BarType.STRONG_BEAR, BarType.ENGULFING_BEAR]
            is_signal_bar = bar_type in [BarType.STRONG_BEAR, BarType.ENGULFING_BEAR, BarType.SHOOTING_STAR, BarType.BEAR]
            is_reversal_bar = bar_type == BarType.SHOOTING_STAR
            is_engulfing = bar_type == BarType.ENGULFING_BEAR

        is_indecision_bar = bar_type in [BarType.DOJI, BarType.INSIDE_BAR, BarType.NARROW_RANGE]

        # Check for consecutive strong bars
        consecutive_strong = self._count_consecutive_strong_bars(candles, direction, self.config.strong_body_min)
        has_two_consecutive_strong = consecutive_strong >= 2

        # =================================================================
        # STRONG SIGNAL CHECKS
        # =================================================================
        strong_reasons = []

        # 1. Two consecutive strong bars
        if has_two_consecutive_strong:
            strong_reasons.append(f"{consecutive_strong} consecutive strong {direction} bars")

        # 2. Three-bar pattern + volume
        if three_bar_aligned and has_volume:
            strong_reasons.append(f"3-bar {three_bar_pattern.pattern.value} + volume")

        # 3. Strong bar + impulse + volume (all three)
        if is_strong_bar and has_impulse and has_volume:
            strong_reasons.append("strong bar + impulse + volume")

        # 4. Engulfing at key level + volume
        if is_engulfing and at_key_level and has_volume:
            level_name = "support" if direction == "long" else "resistance"
            strong_reasons.append(f"engulfing at {level_name} + volume")

        # 5. Failed breakdown/breakout (two-bar) + impulse
        if two_bar_aligned and has_impulse:
            failed_patterns = [TwoBarPattern.FAILED_BREAKDOWN, TwoBarPattern.FAILED_BREAKOUT]
            if two_bar_pattern.pattern in failed_patterns:
                strong_reasons.append(f"{two_bar_pattern.pattern.value} + impulse")

        # 6. Broke through resistance/support with impulse + volume
        if broke_through and has_impulse and has_volume:
            strong_reasons.append("broke level + impulse + volume")

        if strong_reasons:
            confidence = 85.0
            if has_strong_impulse:
                confidence += 5
            if has_strong_volume:
                confidence += 5
            if at_key_level:
                confidence += 5
            return SignalStrength.STRONG, min(100, confidence), "; ".join(strong_reasons)

        # =================================================================
        # MODERATE SIGNAL CHECKS
        # =================================================================
        moderate_reasons = []

        # 1. Single strong bar + impulse (no volume required)
        if is_strong_bar and has_impulse and not has_volume:
            moderate_reasons.append("strong bar + impulse")

        # 2. Single strong bar + volume (no impulse required)
        if is_strong_bar and has_volume and not has_impulse:
            moderate_reasons.append("strong bar + volume")

        # 3. Hammer/shooting star at key level + volume
        if is_reversal_bar and at_key_level and has_volume:
            moderate_reasons.append(f"{bar_type.value} at key level + volume")

        # 4. Two-bar pattern without all confirmations
        if two_bar_aligned and not (has_impulse and has_volume):
            modifier = ""
            if has_impulse:
                modifier = " + impulse"
            elif has_volume:
                modifier = " + volume"
            moderate_reasons.append(f"2-bar {two_bar_pattern.pattern.value}{modifier}")

        # 5. Three-bar pattern without volume
        if three_bar_aligned and not has_volume:
            moderate_reasons.append(f"3-bar {three_bar_pattern.pattern.value} (no volume)")

        # 6. Close breaks prior high/low with volume
        if len(candles) >= 2 and has_volume:
            current = candles[-1]
            prior = candles[-2]
            if direction == "long" and current.close > prior.high:
                moderate_reasons.append("close > prior high + volume")
            elif direction == "short" and current.close < prior.low:
                moderate_reasons.append("close < prior low + volume")

        # 7. Engulfing without volume confirmation
        if is_engulfing and not has_volume:
            moderate_reasons.append(f"{bar_type.value} (no volume)")

        # 8. Reversal bar at key level without volume
        if is_reversal_bar and at_key_level and not has_volume:
            moderate_reasons.append(f"{bar_type.value} at key level")

        if moderate_reasons:
            confidence = 65.0
            if has_impulse:
                confidence += 10
            if has_volume:
                confidence += 10
            if at_key_level:
                confidence += 5
            if at_opposing_level:
                confidence -= 15
            return SignalStrength.MODERATE, max(40, min(80, confidence)), "; ".join(moderate_reasons)

        # =================================================================
        # WEAK SIGNAL CHECKS
        # =================================================================
        weak_reasons = []

        # 1. At opposing level
        if at_opposing_level and not broke_through:
            level_name = "resistance" if direction == "long" else "support"
            weak_reasons.append(f"at {level_name}")

        # 2. Low volume + no impulse
        if not has_volume and not has_impulse:
            weak_reasons.append("no volume/impulse confirmation")

        # 3. Volume divergence
        if has_divergence:
            weak_reasons.append("volume divergence")

        # 4. Indecision bar
        if is_indecision_bar:
            weak_reasons.append(f"{bar_type.value} - needs breakout")

        # 5. Single bar without confirmation
        if is_signal_bar and not has_impulse and not has_volume and not at_key_level:
            weak_reasons.append("single bar, no confirmation")

        # 6. Weak bar type
        if bar_type in [BarType.WEAK_BULL, BarType.WEAK_BEAR]:
            weak_reasons.append(f"{bar_type.value} shows rejection")

        if weak_reasons or not is_signal_bar:
            confidence = 40.0
            if is_signal_bar:
                confidence += 10
            if at_key_level:
                confidence += 10
            if at_opposing_level:
                confidence -= 20
            return SignalStrength.WEAK, max(20, min(60, confidence)), "; ".join(weak_reasons) or "insufficient confirmation"

        # FALLBACK
        return SignalStrength.WEAK, 30.0, "no clear confirmation"

    # =========================================================================
    # SIGNAL DETERMINATION (ENHANCED)
    # =========================================================================

    def _determine_signal(
        self,
        bar_type: BarType,
        trend: TrendState,
        setup: SetupType,
        is_extended: bool,
        current,
        prior,
        candles: List,
        atr: float,
        volume_analysis: VolumeAnalysis = None,
        two_bar_pattern: TwoBarAnalysis = None,
        impulse_analysis: ImpulseAnalysis = None,
        location_analysis: LocationAnalysis = None,
        three_bar_pattern: ThreeBarAnalysis = None
    ) -> SignalResult:
        """
        Determine the trading signal with signal strength framework.

        Returns SignalResult with signal, entry_now, trigger, stop, reason, strength, confidence.
        """
        # Determine direction from setup
        long_setups = {
            SetupType.PULLBACK_LONG, SetupType.REVERSAL_LONG, SetupType.BREAKOUT_LONG,
            SetupType.CONTINUATION_LONG, SetupType.INSIDE_BAR_LONG, SetupType.TWO_BAR_REVERSAL_LONG
        }
        short_setups = {
            SetupType.PULLBACK_SHORT, SetupType.REVERSAL_SHORT, SetupType.BREAKOUT_SHORT,
            SetupType.CONTINUATION_SHORT, SetupType.INSIDE_BAR_SHORT, SetupType.TWO_BAR_REVERSAL_SHORT
        }

        if setup in long_setups:
            direction = "long"
        elif setup in short_setups:
            direction = "short"
        else:
            direction = None

        # Location context
        at_support = location_analysis.at_support if location_analysis else False
        at_resistance = location_analysis.at_resistance if location_analysis else False

        # Check for volume divergence warning
        vol_warning = ""
        vol_downgrade = False
        if volume_analysis:
            if volume_analysis.confirmation == VolumeConfirmation.STRONG_DIVERGENCE:
                vol_warning = " (CAUTION: strong volume divergence)"
                vol_downgrade = True
            elif volume_analysis.confirmation == VolumeConfirmation.DIVERGENCE:
                vol_warning = " (weak volume)"

        # Impulse indicator for reason string
        imp_suffix = ""
        if impulse_analysis and impulse_analysis.is_impulse:
            imp_suffix = " 🚀" if impulse_analysis.is_strong_impulse else " 💨"

        # =================================================================
        # LOCATION-BASED SIGNAL MODIFIERS
        # =================================================================
        location_warning = ""
        location_downgrade = False  # Downgrade ENTER → WAIT
        location_bonus = ""

        if location_analysis:
            # Long setup hitting resistance = downgrade
            if setup in [SetupType.BREAKOUT_LONG, SetupType.PULLBACK_LONG, SetupType.REVERSAL_LONG,
                        SetupType.TWO_BAR_REVERSAL_LONG, SetupType.INSIDE_BAR_LONG]:
                if location_analysis.at_resistance and not location_analysis.broke_resistance:
                    location_warning = " ⚠️@RES"
                    location_downgrade = True
                elif location_analysis.resistance_overhead:
                    location_warning = " (res overhead)"
                elif location_analysis.broke_resistance:
                    location_bonus = " ✅BROKE_RES"

            # Short setup hitting support = downgrade
            if setup in [SetupType.BREAKOUT_SHORT, SetupType.PULLBACK_SHORT, SetupType.REVERSAL_SHORT,
                        SetupType.TWO_BAR_REVERSAL_SHORT, SetupType.INSIDE_BAR_SHORT]:
                if location_analysis.at_support and not location_analysis.broke_support:
                    location_warning = " ⚠️@SUP"
                    location_downgrade = True
                elif location_analysis.support_below:
                    location_warning = " (sup below)"
                elif location_analysis.broke_support:
                    location_bonus = " ✅BROKE_SUP"

        # NO TRADE: Extended (unless strong volume/impulse confirms)
        if is_extended and setup in [SetupType.NONE, SetupType.BREAKOUT_LONG, SetupType.BREAKOUT_SHORT]:
            # Exception: strong volume OR strong impulse can override
            has_strong_confirm = (
                (volume_analysis and volume_analysis.confirmation == VolumeConfirmation.STRONG_CONFIRM) or
                (impulse_analysis and impulse_analysis.is_strong_impulse)
            )
            if has_strong_confirm:
                pass  # Allow trade
            else:
                return SignalResult(
                    signal=EntrySignal.NO_TRADE,
                    entry_now=False,
                    trigger_price=None,
                    stop_price=None,
                    reason="Extended - wait for pullback",
                    strength=SignalStrength.NONE,
                    confidence=0.0
                )

        # NO TRADE: Chop
        if trend == TrendState.CHOP and setup == SetupType.NONE:
            return SignalResult(
                signal=EntrySignal.NO_TRADE,
                entry_now=False,
                trigger_price=None,
                stop_price=None,
                reason="Chop - no clear structure",
                strength=SignalStrength.NONE,
                confidence=0.0
            )

        # NO TRADE: No setup
        if setup == SetupType.NONE:
            return SignalResult(
                signal=EntrySignal.NO_TRADE,
                entry_now=False,
                trigger_price=None,
                stop_price=None,
                reason=f"No setup in {trend.value}",
                strength=SignalStrength.NONE,
                confidence=0.0
            )

        # =================================================================
        # NEW: TWO-BAR REVERSAL SIGNALS
        # =================================================================

        if setup == SetupType.TWO_BAR_REVERSAL_LONG:
            trigger = two_bar_pattern.trigger_price if two_bar_pattern else current.high
            stop = two_bar_pattern.invalidation_price if two_bar_pattern else current.low - atr * 0.2

            # Assess signal strength
            strength, confidence, strength_reason = self._assess_signal_strength(
                "long", bar_type, candles, atr,
                impulse_analysis, volume_analysis,
                two_bar_pattern, three_bar_pattern, location_analysis,
                at_support, at_resistance
            )

            # If current bar already broke trigger
            if current.close > trigger:
                # Downgrade if at resistance or volume diverges
                if location_downgrade or vol_downgrade:
                    reason = f"Two-bar reversal triggered but{location_warning}{vol_warning}"
                    return SignalResult(
                        signal=EntrySignal.WAIT_LONG,
                        entry_now=False,
                        trigger_price=trigger,
                        stop_price=stop,
                        reason=reason,
                        strength=SignalStrength.WEAK,
                        confidence=max(20, confidence - 20)
                    )
                return SignalResult(
                    signal=EntrySignal.ENTER_LONG,
                    entry_now=True,
                    trigger_price=current.close,
                    stop_price=stop,
                    reason=f"Two-bar reversal: {two_bar_pattern.pattern.value}{location_bonus}{vol_warning} [{strength.value}]",
                    strength=strength,
                    confidence=confidence
                )

            return SignalResult(
                signal=EntrySignal.WAIT_LONG,
                entry_now=False,
                trigger_price=trigger,
                stop_price=stop,
                reason=f"Two-bar pattern - wait for break of {trigger:.2f}{location_warning}",
                strength=strength,
                confidence=confidence
            )

        if setup == SetupType.TWO_BAR_REVERSAL_SHORT:
            trigger = two_bar_pattern.trigger_price if two_bar_pattern else current.low
            stop = two_bar_pattern.invalidation_price if two_bar_pattern else current.high + atr * 0.1

            # Assess signal strength
            strength, confidence, strength_reason = self._assess_signal_strength(
                "short", bar_type, candles, atr,
                impulse_analysis, volume_analysis,
                two_bar_pattern, three_bar_pattern, location_analysis,
                at_support, at_resistance
            )

            # If current bar already broke trigger
            if current.close < trigger:
                # Downgrade if at support or volume diverges
                if location_downgrade or vol_downgrade:
                    reason = f"Two-bar reversal triggered but{location_warning}{vol_warning}"
                    return SignalResult(
                        signal=EntrySignal.WAIT_SHORT,
                        entry_now=False,
                        trigger_price=trigger,
                        stop_price=stop,
                        reason=reason,
                        strength=SignalStrength.WEAK,
                        confidence=max(20, confidence - 20)
                    )
                return SignalResult(
                    signal=EntrySignal.ENTER_SHORT,
                    entry_now=True,
                    trigger_price=current.close,
                    stop_price=stop,
                    reason=f"Two-bar reversal: {two_bar_pattern.pattern.value}{location_bonus}{vol_warning} [{strength.value}]",
                    strength=strength,
                    confidence=confidence
                )

            return SignalResult(
                signal=EntrySignal.WAIT_SHORT,
                entry_now=False,
                trigger_price=trigger,
                stop_price=stop,
                reason=f"Two-bar pattern - wait for break of {trigger:.2f}{location_warning}",
                strength=strength,
                confidence=confidence
            )

        # =================================================================
        # LONG SIGNALS
        # =================================================================

        if setup in [SetupType.PULLBACK_LONG, SetupType.REVERSAL_LONG, SetupType.BREAKOUT_LONG]:
            stop = current.low - atr * 0.25

            # Assess signal strength
            strength, confidence, strength_reason = self._assess_signal_strength(
                "long", bar_type, candles, atr,
                impulse_analysis, volume_analysis,
                two_bar_pattern, three_bar_pattern, location_analysis,
                at_support, at_resistance
            )

            # Downgrade to WAIT if at resistance or volume diverges
            if location_downgrade or vol_downgrade:
                trigger = current.high
                reason = f"{setup.value}{location_warning}{vol_warning} - wait for confirmation"
                return SignalResult(
                    signal=EntrySignal.WAIT_LONG,
                    entry_now=False,
                    trigger_price=trigger,
                    stop_price=stop,
                    reason=reason,
                    strength=SignalStrength.WEAK,
                    confidence=max(20, confidence - 20)
                )

            # Use signal strength to determine entry behavior
            if strength == SignalStrength.STRONG:
                return SignalResult(
                    signal=EntrySignal.ENTER_LONG,
                    entry_now=True,
                    trigger_price=current.close,
                    stop_price=stop,
                    reason=f"{setup.value}: {strength_reason}{location_bonus}{imp_suffix}",
                    strength=strength,
                    confidence=confidence
                )

            if strength == SignalStrength.MODERATE:
                # ENTER NOW for strong bar patterns
                if bar_type in [BarType.ENGULFING_BULL, BarType.STRONG_BULL, BarType.HAMMER]:
                    return SignalResult(
                        signal=EntrySignal.ENTER_LONG,
                        entry_now=True,
                        trigger_price=current.close,
                        stop_price=stop,
                        reason=f"{setup.value} + {bar_type.value}{location_bonus}{imp_suffix} [{strength.value}]",
                        strength=strength,
                        confidence=confidence
                    )
                # ENTER NOW: Bull bar closes above prior high
                if bar_type in [BarType.BULL, BarType.WIDE_RANGE] and current.close > prior.high:
                    return SignalResult(
                        signal=EntrySignal.ENTER_LONG,
                        entry_now=True,
                        trigger_price=current.close,
                        stop_price=stop,
                        reason=f"Trigger: close > prior high{location_bonus}{imp_suffix} [{strength.value}]",
                        strength=strength,
                        confidence=confidence
                    )
                # Otherwise wait
                trigger = current.high
                return SignalResult(
                    signal=EntrySignal.WAIT_LONG,
                    entry_now=False,
                    trigger_price=trigger,
                    stop_price=stop,
                    reason=f"{setup.value} - wait for break of {trigger:.2f} [{strength.value}]",
                    strength=strength,
                    confidence=confidence
                )

            # WEAK - always wait for trigger
            trigger = current.high
            return SignalResult(
                signal=EntrySignal.WAIT_LONG,
                entry_now=False,
                trigger_price=trigger,
                stop_price=stop,
                reason=f"{setup.value} - wait for break of {trigger:.2f} ({strength_reason})",
                strength=strength,
                confidence=confidence
            )

        if setup == SetupType.INSIDE_BAR_LONG:
            trigger = current.high
            stop = current.low - atr * 0.1
            return SignalResult(
                signal=EntrySignal.WAIT_LONG,
                entry_now=False,
                trigger_price=trigger,
                stop_price=stop,
                reason=f"Inside bar - wait for upside break{location_warning}",
                strength=SignalStrength.WEAK,
                confidence=40.0
            )

        # =================================================================
        # SHORT SIGNALS
        # =================================================================

        if setup in [SetupType.PULLBACK_SHORT, SetupType.REVERSAL_SHORT, SetupType.BREAKOUT_SHORT]:
            stop = current.high + atr * 0.1

            # Assess signal strength
            strength, confidence, strength_reason = self._assess_signal_strength(
                "short", bar_type, candles, atr,
                impulse_analysis, volume_analysis,
                two_bar_pattern, three_bar_pattern, location_analysis,
                at_support, at_resistance
            )

            # Downgrade to WAIT if at support or volume diverges
            if location_downgrade or vol_downgrade:
                trigger = current.low
                reason = f"{setup.value}{location_warning}{vol_warning} - wait for confirmation"
                return SignalResult(
                    signal=EntrySignal.WAIT_SHORT,
                    entry_now=False,
                    trigger_price=trigger,
                    stop_price=stop,
                    reason=reason,
                    strength=SignalStrength.WEAK,
                    confidence=max(20, confidence - 20)
                )

            # Use signal strength to determine entry behavior
            if strength == SignalStrength.STRONG:
                return SignalResult(
                    signal=EntrySignal.ENTER_SHORT,
                    entry_now=True,
                    trigger_price=current.close,
                    stop_price=stop,
                    reason=f"{setup.value}: {strength_reason}{location_bonus}{imp_suffix}",
                    strength=strength,
                    confidence=confidence
                )

            if strength == SignalStrength.MODERATE:
                # ENTER NOW for strong bar patterns
                if bar_type in [BarType.ENGULFING_BEAR, BarType.STRONG_BEAR, BarType.SHOOTING_STAR]:
                    return SignalResult(
                        signal=EntrySignal.ENTER_SHORT,
                        entry_now=True,
                        trigger_price=current.close,
                        stop_price=stop,
                        reason=f"{setup.value} + {bar_type.value}{location_bonus}{imp_suffix} [{strength.value}]",
                        strength=strength,
                        confidence=confidence
                    )
                # ENTER NOW: Bear bar closes below prior low
                if bar_type in [BarType.BEAR, BarType.WIDE_RANGE] and current.close < prior.low:
                    return SignalResult(
                        signal=EntrySignal.ENTER_SHORT,
                        entry_now=True,
                        trigger_price=current.close,
                        stop_price=stop,
                        reason=f"Trigger: close < prior low{location_bonus}{imp_suffix} [{strength.value}]",
                        strength=strength,
                        confidence=confidence
                    )
                # Otherwise wait
                trigger = current.low
                return SignalResult(
                    signal=EntrySignal.WAIT_SHORT,
                    entry_now=False,
                    trigger_price=trigger,
                    stop_price=stop,
                    reason=f"{setup.value} - wait for break of {trigger:.2f} [{strength.value}]",
                    strength=strength,
                    confidence=confidence
                )

            # WEAK - always wait for trigger
            trigger = current.low
            return SignalResult(
                signal=EntrySignal.WAIT_SHORT,
                entry_now=False,
                trigger_price=trigger,
                stop_price=stop,
                reason=f"{setup.value} - wait for break of {trigger:.2f} ({strength_reason})",
                strength=strength,
                confidence=confidence
            )

        if setup == SetupType.INSIDE_BAR_SHORT:
            trigger = current.low
            stop = current.high + atr * 0.1
            return SignalResult(
                signal=EntrySignal.WAIT_SHORT,
                entry_now=False,
                trigger_price=trigger,
                stop_price=stop,
                reason=f"Inside bar - wait for downside break{location_warning}",
                strength=SignalStrength.WEAK,
                confidence=40.0
            )

        # Fallback
        return SignalResult(
            signal=EntrySignal.NO_TRADE,
            entry_now=False,
            trigger_price=None,
            stop_price=None,
            reason="No actionable signal",
            strength=SignalStrength.NONE,
            confidence=0.0
        )

    # =========================================================================
    # REMAINING METHODS (unchanged from original)
    # =========================================================================

    def _count_consecutive(self, candles: List) -> Tuple[int, int]:
        """Count consecutive bull/bear bars"""
        bull_count = 0
        bear_count = 0
        for c in reversed(candles[-10:]):
            if c.close > c.open:
                if bear_count > 0:
                    break
                bull_count += 1
            elif c.close < c.open:
                if bull_count > 0:
                    break
                bear_count += 1
            else:
                break
        return bull_count, bear_count

    def _count_consecutive_strong_bars(self, candles: List, direction: str, strong_body_min: float) -> int:
        """Count consecutive strong bars in the given direction from the end"""
        count = 0
        for c in reversed(candles[-5:]):
            body = abs(c.close - c.open)
            range_size = c.high - c.low
            if range_size == 0:
                break

            body_ratio = body / range_size
            is_bullish = c.close > c.open

            if direction == "long":
                if is_bullish and body_ratio >= strong_body_min:
                    count += 1
                else:
                    break
            else:
                if not is_bullish and body_ratio >= strong_body_min:
                    count += 1
                else:
                    break

        return count

    def _update_swings(self, candles: List) -> None:
        """Update swing high/low tracking"""
        if len(candles) < 5:
            return
        self._swing_highs = []
        self._swing_lows = []
        for i in range(2, len(candles) - 2):
            if (candles[i].high > candles[i-1].high and
                candles[i].high > candles[i-2].high and
                candles[i].high > candles[i+1].high and
                candles[i].high > candles[i+2].high):
                self._swing_highs.append(i)
            if (candles[i].low < candles[i-1].low and
                candles[i].low < candles[i-2].low and
                candles[i].low < candles[i+1].low and
                candles[i].low < candles[i+2].low):
                self._swing_lows.append(i)

    def _count_hh(self) -> int:
        if len(self._swing_highs) < 2:
            return 0
        return min(len(self._swing_highs) - 1, 3)

    def _count_hl(self) -> int:
        return len(self._swing_lows) // 2

    def _count_lh(self) -> int:
        return len(self._swing_highs) // 2

    def _count_ll(self) -> int:
        return len(self._swing_lows) // 2

    def _determine_trend(self, candles: List) -> Tuple[TrendState, int]:
        """Determine current trend state"""
        if len(candles) < self.config.min_trend_bars:
            return TrendState.CHOP, 0

        lookback = min(self.config.trend_lookback, len(candles))
        recent = candles[-lookback:]

        bull_bars = sum(1 for c in recent if c.close > c.open)
        bear_bars = len(recent) - bull_bars

        first_close = recent[0].close
        last_close = recent[-1].close
        net_change = last_close - first_close

        avg_range = sum(c.high - c.low for c in recent) / len(recent)
        significant_move = abs(net_change) > avg_range * 2

        if bull_bars >= lookback * 0.7 and net_change > 0:
            if significant_move:
                return TrendState.STRONG_UP, bull_bars
            return TrendState.UP, bull_bars

        if bear_bars >= lookback * 0.7 and net_change < 0:
            if significant_move:
                return TrendState.STRONG_DOWN, bear_bars
            return TrendState.DOWN, bear_bars

        if self._last_trend in [TrendState.UP, TrendState.STRONG_UP]:
            if bear_bars >= 2 and bull_bars >= lookback * 0.5:
                return TrendState.PULLBACK_IN_UP, bear_bars

        if self._last_trend in [TrendState.DOWN, TrendState.STRONG_DOWN]:
            if bull_bars >= 2 and bear_bars >= lookback * 0.5:
                return TrendState.PULLBACK_IN_DOWN, bull_bars

        high_of_range = max(c.high for c in recent)
        low_of_range = min(c.low for c in recent)
        range_size = high_of_range - low_of_range

        if range_size < avg_range * 3:
            return TrendState.RANGE, 0

        return TrendState.CHOP, 0

    def _at_level(self, price: float, levels: List[float], atr: float) -> bool:
        """Check if price is at any of the levels"""
        if not levels or atr <= 0:
            return False
        tolerance = atr * 0.3
        for level in levels:
            if abs(price - level) <= tolerance:
                return True
        return False

    def _analyze_location(
        self,
        candle,
        support_levels: List[float],
        resistance_levels: List[float],
        atr: float
    ) -> LocationAnalysis:
        """
        Detailed location analysis for a candle.

        Analyzes FULL candle context (open, high, low, close) to determine:
        - Whether levels were broken (opened one side, closed other side)
        - Whether levels held (tested but closed back)
        - Dynamic S/R flip based on price action, not just close price
        """
        open_price = candle.open
        high = candle.high
        low = candle.low
        close = candle.close

        support_levels = list(support_levels) if support_levels else []
        resistance_levels = list(resistance_levels) if resistance_levels else []

        tolerance = atr * 0.3 if atr > 0 else 0.01

        # =================================================================
        # ANALYZE EACH LEVEL WITH FULL CANDLE CONTEXT
        # =================================================================
        broke_support = False
        broke_resistance = False
        held_support = False
        held_resistance = False

        levels_broken_down = []  # Supports that were broken → become resistance
        levels_broken_up = []    # Resistances that were broken → become support
        levels_held_as_support = []
        levels_held_as_resistance = []

        # Check each support level
        for level in support_levels:
            # BREAK SUPPORT: Bar opened at/above level, closed below level
            # The bar "fell through" the support
            opened_at_or_above = open_price >= level - tolerance
            closed_below = close < level - tolerance
            bar_crossed_level = low < level  # Bar actually touched/crossed the level

            if opened_at_or_above and closed_below and bar_crossed_level:
                broke_support = True
                levels_broken_down.append(level)

            # HELD SUPPORT: Bar tested the level (low near it) but closed above
            # The bar "bounced off" support
            low_tested_level = low <= level + tolerance
            closed_above = close > level - tolerance

            if low_tested_level and closed_above and not closed_below:
                held_support = True
                levels_held_as_support.append(level)

        # Check each resistance level
        for level in resistance_levels:
            # BREAK RESISTANCE: Bar opened at/below level, closed above level
            # The bar "broke through" the resistance
            opened_at_or_below = open_price <= level + tolerance
            closed_above = close > level + tolerance
            bar_crossed_level = high > level  # Bar actually touched/crossed the level

            if opened_at_or_below and closed_above and bar_crossed_level:
                broke_resistance = True
                levels_broken_up.append(level)

            # HELD RESISTANCE: Bar tested the level (high near it) but closed below
            # The bar was "rejected" at resistance
            high_tested_level = high >= level - tolerance
            closed_below = close < level + tolerance

            if high_tested_level and closed_below and not closed_above:
                held_resistance = True
                levels_held_as_resistance.append(level)

        # =================================================================
        # APPLY S/R FLIPS BASED ON BREAKS
        # Broken support → becomes resistance
        # Broken resistance → becomes support
        # =================================================================
        effective_support = [s for s in support_levels if s not in levels_broken_down]
        effective_resistance = [r for r in resistance_levels if r not in levels_broken_up]

        # Add flipped levels
        for level in levels_broken_down:
            if level not in effective_resistance:
                effective_resistance.append(level)

        for level in levels_broken_up:
            if level not in effective_support:
                effective_support.append(level)

        # =================================================================
        # HANDLE LEVELS IN BOTH LISTS (e.g., VWAP as both S and R)
        # Use candle context to determine role
        # =================================================================
        flip_levels = set(effective_support) & set(effective_resistance)
        for level in flip_levels:
            # Determine role based on where the bar traded relative to level
            bar_mostly_above = (open_price + close) / 2 > level
            bar_mostly_below = (open_price + close) / 2 < level

            if bar_mostly_above and close > level:
                # Bar traded above level → level is support
                effective_resistance = [r for r in effective_resistance if r != level]
            elif bar_mostly_below and close < level:
                # Bar traded below level → level is resistance
                effective_support = [s for s in effective_support if s != level]
            # else: bar straddled level - keep in both (true pivot)

        # =================================================================
        # CALCULATE at_support / at_resistance
        # Use effective levels after flip logic
        # =================================================================
        at_support = False
        at_resistance = False

        # At support: price is near a support level AND showing support behavior
        for level in effective_support:
            near_level = abs(close - level) <= tolerance
            # Either: close is at level, OR low tested and held
            if near_level or (low <= level + tolerance and close >= level - tolerance):
                at_support = True
                break

        # At resistance: price is near a resistance level AND showing resistance behavior
        for level in effective_resistance:
            near_level = abs(close - level) <= tolerance
            # Either: close is at level, OR high tested and rejected
            if near_level or (high >= level - tolerance and close <= level + tolerance):
                at_resistance = True
                break

        # =================================================================
        # FIND NEAREST LEVELS (from effective lists)
        # =================================================================
        nearest_support = None
        nearest_resistance = None
        distance_to_support = 999.0
        distance_to_resistance = 999.0

        # Nearest support (below current price)
        supports_below = [s for s in effective_support if s <= close]
        if supports_below:
            nearest_support = max(supports_below)
            distance_to_support = (close - nearest_support) / atr if atr > 0 else 0

        # Nearest resistance (above current price)
        resistances_above = [r for r in effective_resistance if r >= close]
        if resistances_above:
            nearest_resistance = min(resistances_above)
            distance_to_resistance = (nearest_resistance - close) / atr if atr > 0 else 0

        # Check if resistance overhead (within 0.5 ATR above)
        resistance_overhead = (
            nearest_resistance is not None and
            0 < distance_to_resistance <= 0.5
        )

        # Check if support below (within 0.5 ATR below)
        support_below = (
            nearest_support is not None and
            0 < distance_to_support <= 0.5
        )

        return LocationAnalysis(
            at_support=at_support,
            at_resistance=at_resistance,
            broke_resistance=broke_resistance,
            broke_support=broke_support,
            nearest_support=nearest_support,
            nearest_resistance=nearest_resistance,
            distance_to_support_atr=distance_to_support,
            distance_to_resistance_atr=distance_to_resistance,
            resistance_overhead=resistance_overhead,
            support_below=support_below
        )

    def _is_extended(self, current, candles: List, ema: float, atr: float) -> bool:
        """Check if price is extended"""
        if atr <= 0:
            return False
        dist = abs(current.close - ema) / atr
        if dist > self.config.extension_threshold:
            return True
        bull, bear = self._count_consecutive(candles)
        if bull >= self.config.consecutive_for_extended or bear >= self.config.consecutive_for_extended:
            return True
        return False

    def _find_consolidation_start(self, candles: List, atr: float) -> int:
        """
        Dynamically find where consolidation began.

        Logic:
        1. Work backwards from current bar
        2. Stop when we hit an impulse bar (range > 1.3 ATR) - consolidation started after it
        3. Stop when range suddenly expands - that was the prior move
        4. Cap at max_lookback to avoid looking too far

        Returns:
            Index into candles where consolidation started
        """
        if len(candles) < self.config.consol_min_bars:
            return 0

        max_lookback = min(self.config.consol_max_lookback, len(candles))
        impulse_threshold = atr * self.config.impulse_break_threshold
        narrow_threshold = atr * self.config.narrow_bar_threshold

        # Track range characteristics as we go back
        consolidation_start = len(candles) - 1
        consecutive_narrow = 0
        found_narrow_zone = False

        for i in range(len(candles) - 1, max(0, len(candles) - max_lookback) - 1, -1):
            bar = candles[i]
            bar_range = bar.high - bar.low

            # RULE 1: Impulse bar = consolidation started AFTER this bar
            if bar_range > impulse_threshold:
                consolidation_start = i + 1
                break

            # RULE 2: Track narrow bars - consolidation is narrow bar territory
            if bar_range < narrow_threshold:
                consecutive_narrow += 1
                if consecutive_narrow >= 2:
                    found_narrow_zone = True
                consolidation_start = i
            else:
                # If we already found narrow zone and now hit wider bar,
                # consolidation started at the narrow zone
                if found_narrow_zone and bar_range > atr * 1.0:
                    consolidation_start = i + 1
                    break
                consecutive_narrow = 0

            # RULE 3: If we've gone back far enough and found structure, stop
            if i < len(candles) - self.config.consol_default_lookback:
                if found_narrow_zone:
                    break

        # Ensure we have minimum bars
        if len(candles) - consolidation_start < self.config.consol_min_bars:
            consolidation_start = max(0, len(candles) - self.config.consol_min_bars)

        return consolidation_start

    def _get_adaptive_lookback(self, bar_timeframe_minutes: int) -> int:
        """
        Calculate lookback based on timeframe to target ~60-90 minutes of data.
        """
        target_minutes = self.config.consolidation_target_minutes
        calculated = target_minutes // bar_timeframe_minutes

        # Clamp to reasonable bounds
        return max(
            self.config.consol_min_bars,
            min(self.config.consol_max_lookback, calculated)
        )
    def _analyze_consolidation(self, candles: List, atr: float, trend: TrendState, bar_timeframe_minutes:int) -> ConsolidationAnalysis:
        """
        Analyze for consolidation/squeeze with ADAPTIVE lookback.

        Key improvements:
        1. Finds where consolidation actually started (after last impulse)
        2. Timeframe-aware default lookback
        3. Enhanced breakout direction bias
        """
        if len(candles) < self.config.consol_min_bars:
            return self._empty_consolidation()

        # =================================================================
        # ADAPTIVE LOOKBACK: Find where consolidation actually started
        # =================================================================
        consol_start_idx = self._find_consolidation_start(candles, atr)
        recent = candles[consol_start_idx:]

        # Fallback if adaptive finds too few bars
        if len(recent) < self.config.consol_min_bars:
            adaptive_lookback = self._get_adaptive_lookback(bar_timeframe_minutes)
            lookback = min(adaptive_lookback, len(candles))
            recent = candles[-lookback:]
            consol_start_idx = len(candles) - lookback

        current = candles[-1]

        # =================================================================
        # RANGE ANALYSIS
        # =================================================================
        bar_ranges = [c.high - c.low for c in recent]
        avg_range = sum(bar_ranges) / len(bar_ranges) if bar_ranges else atr

        narrow_threshold = avg_range * self.config.narrow_bar_threshold
        narrow_bar_count = sum(1 for r in bar_ranges if r < narrow_threshold)
        very_narrow_count = sum(1 for r in bar_ranges if r < atr * 0.5)

        # Inside bar detection
        inside_bar_count = 0
        for i in range(1, len(recent)):
            if recent[i].high <= recent[i-1].high and recent[i].low >= recent[i-1].low:
                inside_bar_count += 1

        # Consolidation boundaries
        consol_high = max(c.high for c in recent)
        consol_low = min(c.low for c in recent)
        range_size = consol_high - consol_low
        range_size_atr = range_size / atr if atr > 0 else 0

        # =================================================================
        # CONTRACTION ANALYSIS
        # =================================================================
        if len(recent) >= 4:
            first_half = recent[:len(recent)//2]
            second_half = recent[len(recent)//2:]

            first_range = max(c.high for c in first_half) - min(c.low for c in first_half)
            second_range = max(c.high for c in second_half) - min(c.low for c in second_half)
            range_contraction_pct = ((first_range - second_range) / first_range) * 100 if first_range > 0 else 0

            first_ranges = [c.high - c.low for c in first_half]
            second_ranges = [c.high - c.low for c in second_half]
            first_avg = sum(first_ranges) / len(first_ranges) if first_ranges else 1
            second_avg = sum(second_ranges) / len(second_ranges) if second_ranges else 1
            atr_contraction_pct = ((first_avg - second_avg) / first_avg) * 100 if first_avg > 0 else 0

            bodies = [abs(c.close - c.open) for c in recent]
            first_bodies = bodies[:len(bodies)//2]
            second_bodies = bodies[len(bodies)//2:]
            first_body_avg = sum(first_bodies) / len(first_bodies) if first_bodies else 1
            second_body_avg = sum(second_bodies) / len(second_bodies) if second_bodies else 1
            body_contraction_pct = ((first_body_avg - second_body_avg) / first_body_avg) * 100 if first_body_avg > 0 else 0
        else:
            range_contraction_pct = 0
            atr_contraction_pct = 0
            body_contraction_pct = 0

        # =================================================================
        # COILING DETECTION (Higher Lows / Lower Highs)
        # =================================================================
        higher_lows = 0
        lower_highs = 0

        if len(recent) >= 3:
            lows = [c.low for c in recent]
            highs = [c.high for c in recent]

            for i in range(1, len(lows)):
                if lows[i] > lows[i-1]:
                    higher_lows += 1

            for i in range(1, len(highs)):
                if highs[i] < highs[i-1]:
                    lower_highs += 1

        is_coiling = higher_lows >= self.config.coil_min_points and lower_highs >= self.config.coil_min_points

        # Coil tightness
        if len(recent) >= 3:
            recent_highs = [c.high for c in recent[-3:]]
            recent_lows = [c.low for c in recent[-3:]]
            high_range = max(recent_highs) - min(recent_highs)
            low_range = max(recent_lows) - min(recent_lows)
            coil_tightness = max(0, 100 - ((high_range + low_range) / atr) * 50) if atr > 0 else 0
        else:
            coil_tightness = 0

        # =================================================================
        # BREAKOUT DETECTION
        # =================================================================
        prior_bars = recent[:-1] if len(recent) > 1 else recent
        prior_high = max(c.high for c in prior_bars)
        prior_low = min(c.low for c in prior_bars)

        breaking_up = current.close > prior_high and current.close > current.open
        breaking_down = current.close < prior_low and current.close < current.open

        # =================================================================
        # STATE DETERMINATION
        # =================================================================
        has_narrow_bars = narrow_bar_count >= 2 or very_narrow_count >= 1
        has_inside_bars = inside_bar_count >= 1
        has_contraction = range_contraction_pct > 15 or atr_contraction_pct > 15

        # Recent range check (last 4 bars or available)
        recent_subset = recent[-4:] if len(recent) >= 4 else recent
        recent_high = max(c.high for c in recent_subset)
        recent_low = min(c.low for c in recent_subset)
        recent_range = recent_high - recent_low
        recent_range_atr = recent_range / atr if atr > 0 else 0
        recent_is_tight = recent_range_atr <= self.config.squeeze_range_max_atr

        was_consolidating = (
            (has_inside_bars and inside_bar_count >= 2) or
            (has_narrow_bars and narrow_bar_count >= 3) or
            (has_contraction and recent_is_tight)
        )

        if breaking_up and was_consolidating:
            state = ConsolidationState.BREAKING_UP
        elif breaking_down and was_consolidating:
            state = ConsolidationState.BREAKING_DOWN
        elif is_coiling and has_contraction and recent_is_tight:
            state = ConsolidationState.BREAKOUT_PENDING
        elif recent_is_tight and (has_contraction or has_narrow_bars) and range_contraction_pct > self.config.contraction_threshold:
            state = ConsolidationState.SQUEEZE
        elif (has_inside_bars and inside_bar_count >= 2) or (has_narrow_bars and narrow_bar_count >= 3):
            state = ConsolidationState.ESTABLISHED
        elif has_narrow_bars or has_inside_bars or (recent_is_tight and len(recent) >= 3):
            state = ConsolidationState.FORMING
        else:
            state = ConsolidationState.NONE

        # =================================================================
        # BREAKOUT DIRECTION BIAS - ENHANCED
        # =================================================================
        bull_bars = sum(1 for c in recent if c.close > c.open)
        bear_bars = len(recent) - bull_bars
        price_position = (current.close - consol_low) / range_size if range_size > 0 else 0.5

        bias_score = 0.0

        # 1. COILING STRUCTURE (most important)
        if higher_lows >= 4:
            bias_score += min(higher_lows * 0.5, 3.0)
        elif higher_lows >= 2:
            bias_score += 1.0

        if lower_highs >= 4:
            bias_score -= min(lower_highs * 0.5, 3.0)
        elif lower_highs >= 2:
            bias_score -= 1.0

        # 2. COILING PATTERN AMPLIFIER
        if is_coiling:
            if higher_lows > lower_highs + 2:
                bias_score += 1.5
            elif lower_highs > higher_lows + 2:
                bias_score -= 1.5

        # 3. PRICE POSITION
        if price_position > 0.75:
            bias_score += 1.5
        elif price_position > 0.6:
            bias_score += 0.5
        elif price_position < 0.25:
            bias_score -= 1.5
        elif price_position < 0.4:
            bias_score -= 0.5

        # 4. BULL/BEAR BAR COUNT
        if bull_bars > bear_bars + 3:
            bias_score += 1.0
        elif bull_bars > bear_bars + 1:
            bias_score += 0.5
        elif bear_bars > bull_bars + 3:
            bias_score -= 1.0
        elif bear_bars > bull_bars + 1:
            bias_score -= 0.5

        # 5. TREND CONTEXT
        if trend in [TrendState.UP, TrendState.STRONG_UP, TrendState.PULLBACK_IN_UP]:
            bias_score += 0.5
        elif trend in [TrendState.DOWN, TrendState.STRONG_DOWN, TrendState.PULLBACK_IN_DOWN]:
            bias_score -= 0.5

        # 6. LAST BAR DIRECTION
        if current.close > current.open:
            bias_score += 0.5
        elif current.close < current.open:
            bias_score -= 0.5

        # 7. CONTRACTION + COIL COMBO
        if range_contraction_pct > 20 and is_coiling:
            if higher_lows > lower_highs:
                bias_score += 0.5
            elif lower_highs > higher_lows:
                bias_score -= 0.5

        # 8. ACTIVE BREAKOUT (strongest signal)
        if current.close > consol_high and current.close > current.open:
            bias_score += 2.0
        elif current.close < consol_low and current.close < current.open:
            bias_score -= 2.0

        # FINAL DETERMINATION
        if bias_score >= 1.5:
            breakout_direction_bias = "up"
        elif bias_score <= -1.5:
            breakout_direction_bias = "down"
        else:
            breakout_direction_bias = "neutral"

        # =================================================================
        # TRIGGERS
        # =================================================================
        upside_trigger = consol_high + atr * 0.05
        downside_trigger = consol_low - atr * 0.05

        # =================================================================
        # SQUEEZE QUALITY SCORE
        # =================================================================
        squeeze_quality = 0.0

        # Tighter range = better squeeze
        if recent_range_atr <= 0.8:
            squeeze_quality += 30
        elif recent_range_atr <= 1.2:
            squeeze_quality += 20
        elif recent_range_atr <= 1.5:
            squeeze_quality += 10

        # Contraction bonus
        if range_contraction_pct > 50:
            squeeze_quality += 25
        elif range_contraction_pct > 30:
            squeeze_quality += 15
        elif range_contraction_pct > 15:
            squeeze_quality += 5

        # Structure bonus
        squeeze_quality += min(inside_bar_count * 8, 20)
        squeeze_quality += min(narrow_bar_count * 5, 15)

        # Coiling bonus
        if is_coiling:
            squeeze_quality += 15
            # Extra bonus for strong coil
            if higher_lows >= 5 or lower_highs >= 5:
                squeeze_quality += 10

        squeeze_quality = min(100, squeeze_quality)

        return ConsolidationAnalysis(
            state=state,
            consolidation_high=consol_high,
            consolidation_low=consol_low,
            range_size=range_size,
            range_size_atr=range_size_atr,
            bars_in_consolidation=len(recent),
            inside_bar_count=inside_bar_count,
            narrow_bar_count=narrow_bar_count,
            range_contraction_pct=max(0, range_contraction_pct),
            atr_contraction_pct=max(0, atr_contraction_pct),
            body_contraction_pct=max(0, body_contraction_pct),
            is_coiling=is_coiling,
            higher_lows_in_consol=higher_lows,
            lower_highs_in_consol=lower_highs,
            coil_tightness=coil_tightness,
            breakout_direction_bias=breakout_direction_bias,
            upside_trigger=upside_trigger,
            downside_trigger=downside_trigger,
            squeeze_quality=squeeze_quality
        )

    def _empty_consolidation(self) -> ConsolidationAnalysis:
        return ConsolidationAnalysis(
            state=ConsolidationState.NONE,
            consolidation_high=0, consolidation_low=0, range_size=0, range_size_atr=0,
            bars_in_consolidation=0, inside_bar_count=0, narrow_bar_count=0,
            range_contraction_pct=0, atr_contraction_pct=0, body_contraction_pct=0,
            is_coiling=False, higher_lows_in_consol=0, lower_highs_in_consol=0,
            coil_tightness=0, breakout_direction_bias="neutral",
            upside_trigger=0, downside_trigger=0, squeeze_quality=0
        )

    def _analyze_first_bar(
        self, candle, ema, atr, vwap, support_levels, resistance_levels, prior_close,
        volume_analysis: VolumeAnalysis = None,
        impulse_analysis: ImpulseAnalysis = None
    ) -> BarAnalysisResult:
        """
        Analyze first bar of session.
        Now uses volume, impulse, and location analysis for quality/signal.
        """
        o, h, l, c = candle.open, candle.high, candle.low, candle.close

        body = abs(c - o)
        range_size = h - l or 0.0001
        body_ratio = body / range_size
        is_bullish = c > o

        upper_wick = h - max(o, c)
        lower_wick = min(o, c) - l
        upper_ratio = upper_wick / range_size
        lower_ratio = lower_wick / range_size

        if body_ratio > self.config.strong_body_min:
            bar_type = BarType.STRONG_BULL if is_bullish else BarType.STRONG_BEAR
        elif body_ratio < self.config.doji_body_max:
            bar_type = BarType.DOJI
        elif lower_ratio > self.config.hammer_wick_min:
            bar_type = BarType.HAMMER
        elif upper_ratio > self.config.hammer_wick_min:
            bar_type = BarType.SHOOTING_STAR
        elif is_bullish and upper_ratio >= self.config.weak_bar_upper_wick_min:
            bar_type = BarType.WEAK_BULL
        elif not is_bullish and lower_ratio >= self.config.weak_bar_upper_wick_min:
            bar_type = BarType.WEAK_BEAR
        else:
            bar_type = BarType.BULL if is_bullish else BarType.BEAR

        gap_type = "none"
        gap_size_atr = 0.0
        if prior_close and atr > 0:
            gap = o - prior_close
            gap_size_atr = gap / atr
            if gap_size_atr > 1.0:
                gap_type = "gap_up_strong"
            elif gap_size_atr > 0.5:
                gap_type = "gap_up"
            elif gap_size_atr < -1.0:
                gap_type = "gap_down_strong"
            elif gap_size_atr < -0.5:
                gap_type = "gap_down"

        # at_support = self._at_level(c, support_levels, atr)
        # at_resistance = self._at_level(c, resistance_levels, atr)
        at_vwap = abs(c - vwap) < atr * 0.3 if vwap else False

        # Analyze location
        location_analysis = self._analyze_location(candle, support_levels, resistance_levels, atr)

        # Use location analysis results
        at_support = location_analysis.at_support
        at_resistance = location_analysis.at_resistance

        if gap_type in ["gap_up_strong", "gap_up"] and is_bullish:
            trend = TrendState.UP
        elif gap_type in ["gap_down_strong", "gap_down"] and not is_bullish:
            trend = TrendState.DOWN
        elif c > ema:
            trend = TrendState.UP
        elif c < ema:
            trend = TrendState.DOWN
        else:
            trend = TrendState.CHOP

        # =================================================================
        # SETUP DETECTION - Enhanced with impulse, volume, and location
        # =================================================================
        setup = SetupType.NONE
        setup_quality = 0.0

        # Calculate bonuses from impulse and volume
        impulse_bonus = 0
        if impulse_analysis and impulse_analysis.is_impulse:
            impulse_bonus = 15
            if impulse_analysis.is_strong_impulse:
                impulse_bonus = 25

        vol_bonus = 0
        if volume_analysis:
            if volume_analysis.confirmation == VolumeConfirmation.STRONG_CONFIRM:
                vol_bonus = 15
            elif volume_analysis.confirmation == VolumeConfirmation.CONFIRM:
                vol_bonus = 10
            elif volume_analysis.confirmation == VolumeConfirmation.DIVERGENCE:
                vol_bonus = -10
            elif volume_analysis.confirmation == VolumeConfirmation.STRONG_DIVERGENCE:
                vol_bonus = -15

        # Location penalties/bonuses
        long_loc_penalty = 0
        short_loc_penalty = 0
        if location_analysis:
            if location_analysis.at_resistance and not location_analysis.broke_resistance:
                long_loc_penalty = 20
            elif location_analysis.resistance_overhead:
                long_loc_penalty = 10
            if location_analysis.broke_resistance:
                long_loc_penalty = -15  # Bonus (negative penalty)

            if location_analysis.at_support and not location_analysis.broke_support:
                short_loc_penalty = 20
            elif location_analysis.support_below:
                short_loc_penalty = 10
            if location_analysis.broke_support:
                short_loc_penalty = -15  # Bonus

        # Gap + strong bar = breakout
        if gap_type in ["gap_up_strong", "gap_up"] and bar_type == BarType.STRONG_BULL:
            setup = SetupType.BREAKOUT_LONG
            setup_quality = 70.0 + impulse_bonus + vol_bonus - long_loc_penalty
        elif gap_type in ["gap_down_strong", "gap_down"] and bar_type == BarType.STRONG_BEAR:
            setup = SetupType.BREAKOUT_SHORT
            setup_quality = 70.0 + impulse_bonus + vol_bonus - short_loc_penalty

        # Hammer at support
        elif bar_type == BarType.HAMMER and at_support:
            setup = SetupType.REVERSAL_LONG
            setup_quality = 65.0 + vol_bonus - long_loc_penalty
        # Hammer NOT at support - still a setup but lower quality
        elif bar_type == BarType.HAMMER:
            setup = SetupType.REVERSAL_LONG
            setup_quality = 45.0 + vol_bonus - long_loc_penalty

        # Shooting star at resistance
        elif bar_type == BarType.SHOOTING_STAR and at_resistance:
            setup = SetupType.REVERSAL_SHORT
            setup_quality = 65.0 + vol_bonus - short_loc_penalty
        # Shooting star NOT at resistance - still a setup but lower quality
        elif bar_type == BarType.SHOOTING_STAR:
            setup = SetupType.REVERSAL_SHORT
            setup_quality = 45.0 + vol_bonus - short_loc_penalty

        # Impulse bar without gap - trend signal
        elif impulse_analysis and impulse_analysis.is_impulse:
            if is_bullish:
                setup = SetupType.BREAKOUT_LONG
                setup_quality = 55.0 + impulse_bonus + vol_bonus - long_loc_penalty
            else:
                setup = SetupType.BREAKOUT_SHORT
                setup_quality = 55.0 + impulse_bonus + vol_bonus - short_loc_penalty

        setup_quality = max(0, min(100, setup_quality))

        signal_result = self._first_bar_signal(
            bar_type, trend, setup, c, h, l, atr, gap_type,
            impulse_analysis, volume_analysis, location_analysis
        )

        return BarAnalysisResult(
            bar_type=bar_type, is_bullish=is_bullish, body_ratio=body_ratio,
            trend=trend, bars_in_trend=1,
            higher_highs=0, higher_lows=0, lower_highs=0, lower_lows=0,
            setup=setup, setup_quality=setup_quality,
            signal=signal_result.signal, entry_now=signal_result.entry_now,
            trigger_price=signal_result.trigger_price, stop_price=signal_result.stop_price,
            at_support=at_support, at_resistance=at_resistance, at_vwap=at_vwap,
            is_extended=abs(gap_size_atr) > 2.0,
            consecutive_bull=1 if is_bullish else 0,
            consecutive_bear=0 if is_bullish else 1,
            signal_reason=signal_result.reason,
            signal_strength=signal_result.strength,
            signal_strength_confidence=signal_result.confidence,
            signal_strength_reason=signal_result.reason,
            two_bar_pattern=None,
            volume_analysis=volume_analysis,
            impulse_analysis=impulse_analysis,
            location_analysis=location_analysis,
            consolidation=None
        )

    def _first_bar_signal(
        self, bar_type, trend, setup, close, high, low, atr, gap_type,
        impulse_analysis: ImpulseAnalysis = None,
        volume_analysis: VolumeAnalysis = None,
        location_analysis: LocationAnalysis = None
    ) -> SignalResult:
        """
        Determine signal for first bar.
        Enhanced with impulse, volume, and location confirmation.
        Returns SignalResult.
        """
        # Build reason suffix
        vol_suffix = ""
        if volume_analysis:
            if volume_analysis.confirmation == VolumeConfirmation.STRONG_CONFIRM:
                vol_suffix = " +strong vol"
            elif volume_analysis.confirmation == VolumeConfirmation.CONFIRM:
                vol_suffix = " +vol"
            elif volume_analysis.confirmation == VolumeConfirmation.DIVERGENCE:
                vol_suffix = " (weak vol)"
            elif volume_analysis.confirmation == VolumeConfirmation.STRONG_DIVERGENCE:
                vol_suffix = " (vol divergence)"

        imp_suffix = ""
        if impulse_analysis and impulse_analysis.is_impulse:
            imp_suffix = " 🚀impulse" if impulse_analysis.is_strong_impulse else " 💨impulse"

        # Location warnings/bonuses
        loc_suffix = ""
        location_downgrade = False
        if location_analysis:
            # Long setup at resistance
            if setup in [SetupType.BREAKOUT_LONG, SetupType.REVERSAL_LONG]:
                if location_analysis.at_resistance and not location_analysis.broke_resistance:
                    loc_suffix = " ⚠️@RES"
                    location_downgrade = True
                elif location_analysis.broke_resistance:
                    loc_suffix = " ✅BROKE_RES"
            # Short setup at support
            if setup in [SetupType.BREAKOUT_SHORT, SetupType.REVERSAL_SHORT]:
                if location_analysis.at_support and not location_analysis.broke_support:
                    loc_suffix = " ⚠️@SUP"
                    location_downgrade = True
                elif location_analysis.broke_support:
                    loc_suffix = " ✅BROKE_SUP"

        # Determine signal strength based on confirmations
        has_impulse = impulse_analysis and impulse_analysis.is_impulse
        has_strong_impulse = impulse_analysis and impulse_analysis.is_strong_impulse
        has_volume = volume_analysis and volume_analysis.confirmation in [VolumeConfirmation.STRONG_CONFIRM, VolumeConfirmation.CONFIRM]

        # Base strength
        if has_strong_impulse and has_volume:
            strength = SignalStrength.STRONG
            confidence = 85.0
        elif has_impulse or has_volume:
            strength = SignalStrength.MODERATE
            confidence = 70.0
        else:
            strength = SignalStrength.WEAK
            confidence = 45.0

        if location_downgrade:
            strength = SignalStrength.WEAK
            confidence = max(20, confidence - 25)

        # Gap breakout - strong signal (but downgrade if at opposing level)
        if setup == SetupType.BREAKOUT_LONG and bar_type == BarType.STRONG_BULL:
            stop = low - atr * 0.1
            if location_downgrade:
                return SignalResult(
                    signal=EntrySignal.WAIT_LONG, entry_now=False, trigger_price=high, stop_price=stop,
                    reason=f"Gap up + strong bull{loc_suffix} - wait{vol_suffix}",
                    strength=strength, confidence=confidence
                )
            return SignalResult(
                signal=EntrySignal.ENTER_LONG, entry_now=True, trigger_price=close, stop_price=stop,
                reason=f"Gap up + strong bull{imp_suffix}{loc_suffix}{vol_suffix}",
                strength=SignalStrength.STRONG if has_volume else SignalStrength.MODERATE,
                confidence=90.0 if has_volume else 75.0
            )

        if setup == SetupType.BREAKOUT_SHORT and bar_type == BarType.STRONG_BEAR:
            stop = high + atr * 0.1
            if location_downgrade:
                return SignalResult(
                    signal=EntrySignal.WAIT_SHORT, entry_now=False, trigger_price=low, stop_price=stop,
                    reason=f"Gap down + strong bear{loc_suffix} - wait{vol_suffix}",
                    strength=strength, confidence=confidence
                )
            return SignalResult(
                signal=EntrySignal.ENTER_SHORT, entry_now=True, trigger_price=close, stop_price=stop,
                reason=f"Gap down + strong bear{imp_suffix}{loc_suffix}{vol_suffix}",
                strength=SignalStrength.STRONG if has_volume else SignalStrength.MODERATE,
                confidence=90.0 if has_volume else 75.0
            )

        # Impulse breakout (no gap) - can be aggressive if volume confirms AND not at opposing level
        if setup == SetupType.BREAKOUT_LONG and impulse_analysis and impulse_analysis.is_strong_impulse:
            if location_downgrade:
                return SignalResult(
                    signal=EntrySignal.WAIT_LONG, entry_now=False, trigger_price=high, stop_price=low - atr * 0.1,
                    reason=f"Impulse bull{loc_suffix} - wait for confirmation{vol_suffix}",
                    strength=strength, confidence=confidence
                )
            if volume_analysis and volume_analysis.confirmation in [VolumeConfirmation.STRONG_CONFIRM, VolumeConfirmation.CONFIRM]:
                stop = low - atr * 0.1
                return SignalResult(
                    signal=EntrySignal.ENTER_LONG, entry_now=True, trigger_price=close, stop_price=stop,
                    reason=f"Strong impulse bull{loc_suffix}{vol_suffix}",
                    strength=SignalStrength.STRONG, confidence=90.0
                )
            else:
                return SignalResult(
                    signal=EntrySignal.WAIT_LONG, entry_now=False, trigger_price=high, stop_price=low - atr * 0.1,
                    reason=f"Impulse bull - wait for confirmation{vol_suffix}",
                    strength=SignalStrength.MODERATE, confidence=65.0
                )

        if setup == SetupType.BREAKOUT_SHORT and impulse_analysis and impulse_analysis.is_strong_impulse:
            if location_downgrade:
                return SignalResult(
                    signal=EntrySignal.WAIT_SHORT, entry_now=False, trigger_price=low, stop_price=high + atr * 0.1,
                    reason=f"Impulse bear{loc_suffix} - wait for confirmation{vol_suffix}",
                    strength=strength, confidence=confidence
                )
            if volume_analysis and volume_analysis.confirmation in [VolumeConfirmation.STRONG_CONFIRM, VolumeConfirmation.CONFIRM]:
                stop = high + atr * 0.1
                return SignalResult(
                    signal=EntrySignal.ENTER_SHORT, entry_now=True, trigger_price=close, stop_price=stop,
                    reason=f"Strong impulse bear{loc_suffix}{vol_suffix}",
                    strength=SignalStrength.STRONG, confidence=90.0
                )
            else:
                return SignalResult(
                    signal=EntrySignal.WAIT_SHORT, entry_now=False, trigger_price=low, stop_price=high + atr * 0.1,
                    reason=f"Impulse bear - wait for confirmation{vol_suffix}",
                    strength=SignalStrength.MODERATE, confidence=65.0
                )

        # Reversal setups
        if setup == SetupType.REVERSAL_LONG:
            trigger = high
            stop = low - atr * 0.1
            return SignalResult(
                signal=EntrySignal.WAIT_LONG, entry_now=False, trigger_price=trigger, stop_price=stop,
                reason=f"Hammer - wait for break of high{loc_suffix}{vol_suffix}",
                strength=SignalStrength.WEAK, confidence=50.0
            )

        if setup == SetupType.REVERSAL_SHORT:
            trigger = low
            stop = high + atr * 0.1
            return SignalResult(
                signal=EntrySignal.WAIT_SHORT, entry_now=False, trigger_price=trigger, stop_price=stop,
                reason=f"Shooting star - wait for break of low{loc_suffix}{vol_suffix}",
                strength=SignalStrength.WEAK, confidence=50.0
            )

        # Trend bias
        if trend == TrendState.UP:
            return SignalResult(
                signal=EntrySignal.WAIT_LONG, entry_now=False, trigger_price=high, stop_price=low - atr * 0.1,
                reason=f"First bar bullish - wait for setup{imp_suffix}",
                strength=SignalStrength.WEAK, confidence=40.0
            )
        elif trend == TrendState.DOWN:
            return SignalResult(
                signal=EntrySignal.WAIT_SHORT, entry_now=False, trigger_price=low, stop_price=high + atr * 0.1,
                reason=f"First bar bearish - wait for setup{imp_suffix}",
                strength=SignalStrength.WEAK, confidence=40.0
            )

        return SignalResult(
            signal=EntrySignal.NO_TRADE, entry_now=False, trigger_price=None, stop_price=None,
            reason="First bar unclear - wait",
            strength=SignalStrength.NONE, confidence=0.0
        )

    def _analyze_early_session(
        self, candles, ema, atr, vwap, support_levels, resistance_levels, prior_close,
        volume_analysis: VolumeAnalysis = None,
        impulse_analysis: ImpulseAnalysis = None
    ):
        """
        Analyze bars 2-3 of session.
        Enhanced with volume, impulse, and location analysis.
        """
        current = candles[-1]
        prior = candles[-2]

        bar_type, is_bullish, body_ratio = self._classify_bar(current, prior, atr)
        consecutive_bull, consecutive_bear = self._count_consecutive(candles)

        bull_bars = sum(1 for c in candles if c.close > c.open)
        bear_bars = len(candles) - bull_bars

        if bull_bars > bear_bars:
            trend = TrendState.UP
            bars_in_trend = bull_bars
        elif bear_bars > bull_bars:
            trend = TrendState.DOWN
            bars_in_trend = bear_bars
        else:
            trend = TrendState.RANGE
            bars_in_trend = 0

        # Analyze location with full candle context
        location_analysis = self._analyze_location(current, support_levels, resistance_levels, atr)

        # Use location analysis results
        at_support = location_analysis.at_support
        at_resistance = location_analysis.at_resistance
        at_vwap = abs(current.close - vwap) < atr * 0.3 if vwap else False
        is_extended = consecutive_bull >= self.config.consecutive_for_extended  or consecutive_bear >= self.config.consecutive_for_extended

        setup, setup_quality = self._detect_early_setup(
            bar_type, trend, at_support, at_resistance, at_vwap,
            candles, consecutive_bull, consecutive_bear,
            volume_analysis, impulse_analysis, location_analysis  # Pass analyses
        )

        signal_result = self._determine_signal(
            bar_type, trend, setup, is_extended,
            current, prior, candles, atr,
            volume_analysis, None, impulse_analysis, location_analysis, None  # Pass analyses
        )

        return BarAnalysisResult(
            bar_type=bar_type, is_bullish=is_bullish, body_ratio=body_ratio,
            trend=trend, bars_in_trend=bars_in_trend,
            higher_highs=0, higher_lows=0, lower_highs=0, lower_lows=0,
            setup=setup, setup_quality=setup_quality,
            signal=signal_result.signal, entry_now=signal_result.entry_now,
            trigger_price=signal_result.trigger_price, stop_price=signal_result.stop_price,
            at_support=at_support, at_resistance=at_resistance, at_vwap=at_vwap,
            is_extended=is_extended,
            consecutive_bull=consecutive_bull, consecutive_bear=consecutive_bear,
            signal_reason=signal_result.reason,
            signal_strength=signal_result.strength,
            signal_strength_confidence=signal_result.confidence,
            signal_strength_reason=signal_result.reason,
            two_bar_pattern=None,
            volume_analysis=volume_analysis,
            impulse_analysis=impulse_analysis,
            location_analysis=location_analysis,
            consolidation=None
        )

    def _detect_early_setup(
        self, bar_type, trend, at_support, at_resistance, at_vwap,
        candles, consecutive_bull, consecutive_bear,
        volume_analysis: VolumeAnalysis = None,
        impulse_analysis: ImpulseAnalysis = None,
        location_analysis: LocationAnalysis = None
    ):
        """
        Detect setup in early session.
        Enhanced with volume, impulse, and location analysis.
        """
        quality = 50.0

        # Calculate bonuses
        impulse_bonus = 0
        if impulse_analysis and impulse_analysis.is_impulse:
            impulse_bonus = 15 if impulse_analysis.is_strong_impulse else 10

        vol_bonus = 0
        if volume_analysis:
            if volume_analysis.confirmation == VolumeConfirmation.STRONG_CONFIRM:
                vol_bonus = 15
            elif volume_analysis.confirmation == VolumeConfirmation.CONFIRM:
                vol_bonus = 10
            elif volume_analysis.confirmation == VolumeConfirmation.DIVERGENCE:
                vol_bonus = -10
            elif volume_analysis.confirmation == VolumeConfirmation.STRONG_DIVERGENCE:
                vol_bonus = -15

        # Location penalties
        long_loc_penalty = 0
        short_loc_penalty = 0
        if location_analysis:
            if location_analysis.at_resistance and not location_analysis.broke_resistance:
                long_loc_penalty = 20
            elif location_analysis.resistance_overhead:
                long_loc_penalty = 10
            if location_analysis.broke_resistance:
                long_loc_penalty = -15

            if location_analysis.at_support and not location_analysis.broke_support:
                short_loc_penalty = 20
            elif location_analysis.support_below:
                short_loc_penalty = 10
            if location_analysis.broke_support:
                short_loc_penalty = -15

        if bar_type == BarType.INSIDE_BAR:
            if trend == TrendState.UP:
                q = quality + 15 + vol_bonus - long_loc_penalty
                return SetupType.INSIDE_BAR_LONG, max(0, q)
            elif trend == TrendState.DOWN:
                q = quality + 15 + vol_bonus - short_loc_penalty
                return SetupType.INSIDE_BAR_SHORT, max(0, q)

        if bar_type == BarType.HAMMER and at_support:
            q = quality + 20 + vol_bonus - long_loc_penalty
            return SetupType.REVERSAL_LONG, max(0, q)

        # Hammer NOT at support - lower quality but still valid
        if bar_type == BarType.HAMMER:
            q = quality + vol_bonus - long_loc_penalty
            return SetupType.REVERSAL_LONG, max(0, q)

        if bar_type == BarType.SHOOTING_STAR and at_resistance:
            q = quality + 20 + vol_bonus - short_loc_penalty
            return SetupType.REVERSAL_SHORT, max(0, q)

        # Shooting star NOT at resistance - lower quality but still valid
        if bar_type == BarType.SHOOTING_STAR:
            q = quality + vol_bonus - short_loc_penalty
            return SetupType.REVERSAL_SHORT, max(0, q)

        if len(candles) == 2:
            first = candles[0]
            second = candles[1]
            if (first.close > first.open and second.close > second.open and
                bar_type in [BarType.STRONG_BULL, BarType.BULL]):
                q = quality + 10 + impulse_bonus + vol_bonus - long_loc_penalty
                return SetupType.BREAKOUT_LONG, max(0, q)
            if (first.close < first.open and second.close < second.open and
                bar_type in [BarType.STRONG_BEAR, BarType.BEAR]):
                q = quality + 10 + impulse_bonus + vol_bonus - short_loc_penalty
                return SetupType.BREAKOUT_SHORT, max(0, q)

        if at_vwap:
            if trend == TrendState.UP and bar_type in [BarType.BULL, BarType.STRONG_BULL, BarType.HAMMER]:
                q = quality + 10 + vol_bonus - long_loc_penalty
                return SetupType.PULLBACK_LONG, max(0, q)
            elif trend == TrendState.DOWN and bar_type in [BarType.BEAR, BarType.STRONG_BEAR, BarType.SHOOTING_STAR]:
                q = quality + 10 + vol_bonus - short_loc_penalty
                return SetupType.PULLBACK_SHORT, max(0, q)

        # Impulse bar with no other setup
        if impulse_analysis and impulse_analysis.is_impulse:
            if impulse_analysis.direction == "bull":
                q = quality + impulse_bonus + vol_bonus - long_loc_penalty
                return SetupType.BREAKOUT_LONG, max(0, q)
            elif impulse_analysis.direction == "bear":
                q = quality + impulse_bonus + vol_bonus - short_loc_penalty
                return SetupType.BREAKOUT_SHORT, max(0, q)

        return SetupType.NONE, 0.0

    def _empty_result(self, reason: str) -> BarAnalysisResult:
        """Return empty result"""
        return BarAnalysisResult(
            bar_type=BarType.NEUTRAL, is_bullish=True, body_ratio=0.0,
            trend=TrendState.CHOP, bars_in_trend=0,
            higher_highs=0, higher_lows=0, lower_highs=0, lower_lows=0,
            setup=SetupType.NONE, setup_quality=0.0,
            signal=EntrySignal.NO_TRADE, entry_now=False,
            trigger_price=None, stop_price=None,
            at_support=False, at_resistance=False, at_vwap=False, is_extended=False,
            consecutive_bull=0, consecutive_bear=0, signal_reason=reason,
            signal_strength=SignalStrength.NONE,
            signal_strength_confidence=0.0,
            signal_strength_reason=reason,
            two_bar_pattern=None, volume_analysis=None, impulse_analysis=None,
            location_analysis=None, consolidation=None
        )


# =============================================================================
# USAGE EXAMPLE
# =============================================================================

if __name__ == "__main__":
    from dataclasses import dataclass

    @dataclass
    class MockCandle:
        open: float
        high: float
        low: float
        close: float
        volume: int = 1000
        rvol_slot_20: float = 1.0
        vol_z: float = 0.0
        delta_proxy: float = 0.0
        delta_confidence: float = 50.0
        flow_state: object = None

    # Simulate: Weak bull bar followed by hammer at support
    candles = [
        MockCandle(100, 101, 99.5, 100.8),    # Bull
        MockCandle(100.8, 102, 100.5, 101.8), # Bull
        MockCandle(101.8, 103, 101.5, 102.7), # Bull
        MockCandle(102.7, 104.5, 102.5, 103.2, rvol_slot_20=0.9),  # Weak bull (big upper wick)
        MockCandle(103.2, 103.5, 101.5, 103.0, rvol_slot_20=1.8, delta_proxy=5000),  # Hammer with volume
    ]

    analyzer = BarAnalyzer()
    result = analyzer.analyze(
        candles,
        ema=102.0,
        atr=1.0,
        vwap=102.5,
        support_levels=[101.5, 100.0],
        resistance_levels=[104.5, 105.0]
    )

    # =========================================================================
    # DEMO: Different logging methods
    # =========================================================================

    print("=" * 70)
    print("1. STANDARD __str__ OUTPUT")
    print("=" * 70)
    print(result)
    print()

    print("=" * 70)
    print("2. ONE-LINER (compact logging)")
    print("=" * 70)
    print(result.to_one_liner())
    print()

    print("=" * 70)
    print("3. WRITE_TO (structured log lines)")
    print("=" * 70)
    notes: List[str] = []
    result.write_to(notes, prefix="[BAR5] ", include_components=True)
    for line in notes:
        print(line)
    print()

    print("=" * 70)
    print("4. TO_LOG_DICT (JSON-friendly)")
    print("=" * 70)
    import json
    log_dict = result.to_log_dict()
    print(json.dumps(log_dict, indent=2))
    print()

    # =========================================================================
    # DEMO: Component-level logging
    # =========================================================================

    print("=" * 70)
    print("5. COMPONENT-LEVEL LOGGING")
    print("=" * 70)

    if result.two_bar_pattern:
        two_bar_notes: List[str] = []
        result.two_bar_pattern.write_to(two_bar_notes, prefix="  ")
        print("Two-Bar Pattern:")
        for line in two_bar_notes:
            print(line)

    if result.volume_analysis:
        vol_notes: List[str] = []
        result.volume_analysis.write_to(vol_notes, prefix="  ")
        print("\nVolume Analysis:")
        for line in vol_notes:
            print(line)

    if result.consolidation:
        consol_notes: List[str] = []
        result.consolidation.write_to(consol_notes, prefix="  ")
        print("\nConsolidation:")
        for line in consol_notes:
            print(line)


# =============================================================================
# CANDLE FIELD MAPPING REFERENCE
# =============================================================================
"""
CANDLE DATACLASS FIELD MAPPING
==============================

This analyzer is optimized to use pre-calculated fields from your Candle dataclass.
All fields are optional with sensible fallbacks.

REQUIRED (minimum):
    open, high, low, close

GEOMETRY (pre-calculated, avoids redundant computation):
    range / range_size          -> high - low
    body / body_size            -> abs(close - open)
    body_frac                   -> body / range
    upper_wick                  -> high - max(open, close)
    lower_wick                  -> min(open, close) - low
    buying_pressure             -> (close - low) / range

VOLUME/RVOL:
    rvol (property)             -> Uses fallback: rvol_slot_20 -> rvol_cum_20 -> intraday_rvol_20
    rvol_slot_20                -> Slot-based relative volume (most accurate)
    vol_z / vol_z_session       -> Volume z-score
    is_high_rvol (property)     -> rvol >= 1.5
    is_very_high_rvol (property)-> rvol >= 2.0

ORDER FLOW:
    delta_proxy                 -> Order flow delta (+ve buying, -ve selling)
    composite_delta             -> Weighted combo (preferred over delta_proxy)
    delta_confidence            -> 0-100 confidence in delta direction
    clv                         -> Close Location Value [-1, 1]
    flow_state                  -> FlowState(direction, energy, momentum, confidence)

INDICATORS (used if params not passed):
    atr                         -> ATR for normalization
    vwap                        -> VWAP price
    ema39 / ema50               -> EMA value
    range_vs_atr                -> Pre-calculated range / atr

STRUCTURE:
    swing_high                  -> Auto-added to resistance_levels
    swing_low                   -> Auto-added to support_levels
    supertrend                  -> +1 uptrend, -1 downtrend

CLASSIFICATION PROPERTIES (used if available):
    is_bull_bar                 -> Basic bull bar
    is_strong_bull_bar          -> Strong bull (body >= 60%, close >= 70%)
    is_bear_bar                 -> Basic bear bar
    is_strong_bear_bar          -> Strong bear
    is_weak_bear_bar            -> Weak bear with rejection wick
    is_inside_bar(prev)         -> Inside bar method

PATTERNS (pre-detected):
    micro_pattern               -> e.g., 'inside_bar_bullish_breakout'
    micro_confidence            -> 0-100
    absorption_type             -> 'buying_absorption', 'selling_absorption', etc.
    divergence_type             -> 'bullish_divergence', 'bearish_divergence'
    pattern_confluence          -> Pattern aligns with order flow

SESSION:
    session_id                  -> e.g., '2025-09-15'
    in_rth                      -> True if in Regular Trading Hours
    session_index               -> 0-based index within session

USAGE EXAMPLE:
--------------
from bar_analyzer_enhanced import BarAnalyzer

analyzer = BarAnalyzer()

# Option 1: Let analyzer use Candle's embedded indicators
result = analyzer.analyze(
    candles=candles,  # List[Candle]
    support_levels=[daily_low, vwap_lower],
    resistance_levels=[daily_high, vwap_upper]
)
# Uses candle.ema39, candle.atr, candle.vwap automatically

# Option 2: Override with explicit values  
result = analyzer.analyze(
    candles=candles,
    ema=custom_ema,
    atr=daily_atr,
    vwap=session_vwap,
    support_levels=[...],
    resistance_levels=[...]
)

# Check results
if result.signal in [EntrySignal.ENTER_LONG, EntrySignal.WAIT_LONG]:
    print(f"Bullish: {result.setup.value} Q={result.setup_quality}")
    print(f"Trigger: {result.trigger_price}, Stop: {result.stop_price}")
    
    if result.three_bar_pattern.pattern != ThreeBarPattern.NONE:
        print(f"3-bar: {result.three_bar_pattern.pattern.value}")
    
    if result.volume_analysis.confirmation == VolumeConfirmation.STRONG_CONFIRM:
        print("Volume confirmed!")
"""