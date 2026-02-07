"""
Integrated Market Structure + Session-Aware Bar Analysis

Combines:
1. MarketStructureAnalyzer - Zones, barriers, structural bias
2. SessionContext - Session phase tracking (IB, ORB, early session)
3. SessionAwareBarAnalyzer - Enhanced bar analysis with impulse/volume/location

Architecture:
    candles
       │
       ▼
    ┌──────────────────────────┐
    │  MarketStructureAnalyzer │ → Zone, Barriers, Bias
    └──────────────────────────┘
       │
       ▼
    ┌──────────────────────────┐
    │ SessionAwareBarAnalyzer  │ → Setup, Signal, Quality (with phase adjustments)
    │  (uses SessionContext)   │    + Impulse/Volume/Location/TwoBar
    └──────────────────────────┘
       │
       ▼
    ┌──────────────────────────┐
    │    TradeDecision         │ → Final actionable output
    └──────────────────────────┘

Key enhancements over original MarketStructureContext:
- Session phase awareness (NO_TRADE during IB, cautious during early session)
- Impulse tracking across session
- Volume confirmation integrated
- Location-aware signals (resistance/support proximity)
- Two-bar pattern detection
- Phase-adjusted quality and signals
"""

from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Tuple
from enum import Enum
from datetime import datetime, date, time, timedelta
# =============================================================================
# IMPORTS FROM ENHANCED MODULES
# =============================================================================

# Import enhanced bar analyzer components
from trading.bar_analyzer_enhanced import (
    BarAnalyzer, BarAnalyzerConfig, BarAnalysisResult,
    BarType, TrendState, SetupType, EntrySignal,
    ConsolidationState, ConsolidationAnalysis,
    VolumeAnalysis, VolumeConfirmation,
    ImpulseAnalysis, LocationAnalysis,
    TwoBarPattern, TwoBarAnalysis
)
from trading.config_5min_recommended import BAR_CONFIG_5MIN, SESSION_CONFIG_5MIN
from trading.order_flow_models import OFSDecision

# Import session context
from trading.session_context import (
    SessionContext, SessionContextBuilder, SessionConfig,
    SessionPhase, PhaseTradeStyle, PhaseAdjustment,
    get_phase_adjustment
)

# Import session-aware bar analyzer
from trading.bar_analyzer_session_integration import (
    SessionAwareBarAnalyzer, SessionAwareResult
)


# =============================================================================
# ENUMS
# =============================================================================

class Zone(Enum):
    """Which zone is price in?"""
    ABOVE_UPPER_BAND = "above_upper_band"
    UPPER_BAND_TO_EMA = "upper_band_to_ema"
    AT_EMA = "at_ema"
    EMA_TO_LOWER_BAND = "ema_to_lower_band"
    BELOW_LOWER_BAND = "below_lower_band"


class DirectionalBias(Enum):
    """What does the structure tell us?"""
    STRONG_LONG = "strong_long"
    LONG = "long"
    NEUTRAL = "neutral"
    SHORT = "short"
    STRONG_SHORT = "strong_short"
    NO_TRADE = "no_trade"


class BarrierType(Enum):
    """Types of barriers that act as S/R"""
    DAILY_HOD = "daily_hod"
    DAILY_LOD = "daily_lod"
    SESSION_HIGH = "session_high"
    SESSION_LOW = "session_low"
    SESSION_OPEN = "session_open"
    YESTERDAY_POC = "yesterday_poc"
    YESTERDAY_VAH = "yesterday_vah"
    YESTERDAY_VAL = "yesterday_val"
    YESTERDAY_HIGH = "yesterday_high"
    YESTERDAY_LOW = "yesterday_low"
    EMA39 = "ema39"
    EMA39_UPPER_BAND = "ema39_upper_band"
    EMA39_LOWER_BAND = "ema39_lower_band"
    VWAP = "vwap"
    VWAP_UPPER_1 = "vwap_upper_1"
    VWAP_LOWER_1 = "vwap_lower_1"
    IB_HIGH = "ib_high"
    IB_LOW = "ib_low"
    IB_EXTN_1 = "ib_extension_1"
    IB_EXTN_2 = "ib_extension_2"
    BODY_HIGH = "body_high"
    BODY_LOW = "body_low"
    SWING_HIGH = "swing_high"
    SWING_LOW = "swing_low"


class BarrierStrength(Enum):
    """How strong is this barrier?"""
    UNTESTED = "untested"
    WEAK = "weak"
    MODERATE = "moderate"
    STRONG = "strong"
    CONFIRMED = "confirmed"


class GapType(Enum):
    """Type of gap at open"""
    GAP_UP_ABOVE_RANGE = "gap_up_above_range"
    GAP_UP_IN_RANGE = "gap_up_in_range"
    NO_GAP = "no_gap"
    GAP_DOWN_IN_RANGE = "gap_down_in_range"
    GAP_DOWN_BELOW_RANGE = "gap_down_below_range"


# =============================================================================
# DATACLASSES WITH WRITE_TO METHODS
# =============================================================================

@dataclass
class Barrier:
    """A price barrier that acts as support or resistance"""
    price: float
    barrier_type: BarrierType
    strength: BarrierStrength
    is_resistance: bool
    touches: int = 0
    last_touch_bar: int = -1
    confirmed_by_bar: bool = False
    confirmed_by_inside_bar: bool = False
    broken: bool = False
    broken_bar: Optional[int] = None
    original_resistance: Optional[bool] = None

    def __str__(self) -> str:
        role = "R" if self.is_resistance else "S"
        if self.broken and self.original_resistance is not None:
            original = "R" if self.original_resistance else "S"
            flip_indicator = f"({original}→{role})"
        else:
            flip_indicator = f"({role})"

        if self.confirmed_by_bar and self.confirmed_by_inside_bar:
            status = "✓✓"
        elif self.confirmed_by_bar:
            status = "✓"
        elif self.confirmed_by_inside_bar:
            status = "◼"
        elif self.broken:
            status = "⟳"
        else:
            status = ""

        return f"{self.barrier_type.value}{flip_indicator}@{self.price:.2f}{status}"

    def write_to(self, notes: List[str], prefix: str = "") -> None:
        """Write barrier to log in parseable format"""
        role = "resistance" if self.is_resistance else "support"
        conf_parts = []
        if self.confirmed_by_bar:
            conf_parts.append("bar")
        if self.confirmed_by_inside_bar:
            conf_parts.append("inside")
        conf_str = "+".join(conf_parts) if conf_parts else "none"
        broken_str = f"bar_{self.broken_bar}" if self.broken else "intact"

        notes.append(
            f"{prefix}[BARRIER] type={self.barrier_type.value} price={self.price:.2f} "
            f"role={role} strength={self.strength.value} touches={self.touches} "
            f"confirmed={conf_str} status={broken_str}"
        )


@dataclass
class ZoneAnalysis:
    """Analysis of the current zone"""
    zone: Zone
    zone_description: str
    ema39: float
    ema39_slope: float
    ema39_slope_bias: str
    upper_band: float
    lower_band: float
    atr: float
    distance_to_ema: float
    distance_to_upper_band: float
    distance_to_lower_band: float
    zone_favors: str
    long_has_room: bool
    short_has_room: bool

    def write_to(self, notes: List[str], prefix: str = "") -> None:
        """Write zone analysis to log in parseable format"""
        notes.append(f"{prefix}[ZONE] type={self.zone.value} favors={self.zone_favors}")
        notes.append(
            f"{prefix}[ZONE] ema39={self.ema39:.2f} slope={self.ema39_slope:.4f} "
            f"slope_bias={self.ema39_slope_bias}"
        )
        notes.append(
            f"{prefix}[ZONE] upper_band={self.upper_band:.2f} lower_band={self.lower_band:.2f} "
            f"atr={self.atr:.2f}"
        )
        notes.append(
            f"{prefix}[ZONE] dist_ema={self.distance_to_ema:.2f} "
            f"dist_upper={self.distance_to_upper_band:.2f} "
            f"dist_lower={self.distance_to_lower_band:.2f}"
        )
        notes.append(
            f"{prefix}[ZONE] long_has_room={self.long_has_room} short_has_room={self.short_has_room}"
        )


@dataclass
class BarrierAnalysis:
    """Analysis of all barriers"""
    current_price: float
    barriers: List[Barrier]
    nearest_resistance: Optional[Barrier]
    nearest_support: Optional[Barrier]
    distance_to_nearest_resistance: float
    distance_to_nearest_support: float
    active_resistance: List[Barrier]
    active_support: List[Barrier]
    recently_broken: List[Barrier]
    resistance_cluster: Optional[Tuple[float, float]]
    support_cluster: Optional[Tuple[float, float]]
    all_resistance_above: List[Barrier] = field(default_factory=list)
    all_support_below: List[Barrier] = field(default_factory=list)

    def get_nearest_resistance_above(self, price: float, min_distance: float = 0) -> Optional[Barrier]:
        """Get nearest resistance above given price"""
        above = [b for b in self.all_resistance_above if b.price > price + min_distance]
        return min(above, key=lambda b: b.price) if above else None


    def write_to(self, notes: List[str], prefix: str = "", include_all_barriers: bool = False) -> None:
        """Write barrier analysis to log in parseable format"""
        notes.append(f"{prefix}[BARRIER_ANALYSIS] current_price={self.current_price:.2f}")

        # Nearest levels
        if self.nearest_resistance:
            notes.append(
                f"{prefix}[BARRIER_ANALYSIS] nearest_resistance={self.nearest_resistance.price:.2f} "
                f"type={self.nearest_resistance.barrier_type.value} "
                f"dist_atr={self.distance_to_nearest_resistance:.2f}"
            )
        else:
            notes.append(f"{prefix}[BARRIER_ANALYSIS] nearest_resistance=none")

        if self.nearest_support:
            notes.append(
                f"{prefix}[BARRIER_ANALYSIS] nearest_support={self.nearest_support.price:.2f} "
                f"type={self.nearest_support.barrier_type.value} "
                f"dist_atr={self.distance_to_nearest_support:.2f}"
            )
        else:
            notes.append(f"{prefix}[BARRIER_ANALYSIS] nearest_support=none")

        # Active barriers
        active_res_str = ",".join([f"{b.price:.2f}" for b in self.active_resistance[:5]])
        active_sup_str = ",".join([f"{b.price:.2f}" for b in self.active_support[:5]])
        notes.append(
            f"{prefix}[BARRIER_ANALYSIS] active_resistance=[{active_res_str}] "
            f"active_support=[{active_sup_str}]"
        )

        # Clusters
        if self.resistance_cluster:
            notes.append(
                f"{prefix}[BARRIER_ANALYSIS] resistance_cluster="
                f"{self.resistance_cluster[0]:.2f}-{self.resistance_cluster[1]:.2f}"
            )
        if self.support_cluster:
            notes.append(
                f"{prefix}[BARRIER_ANALYSIS] support_cluster="
                f"{self.support_cluster[0]:.2f}-{self.support_cluster[1]:.2f}"
            )

        # Recently broken
        if self.recently_broken:
            broken_str = ",".join([f"{b.barrier_type.value}@{b.price:.2f}" for b in self.recently_broken[:3]])
            notes.append(f"{prefix}[BARRIER_ANALYSIS] recently_broken=[{broken_str}]")

        # Optionally include all barriers
        if include_all_barriers:
            notes.append(f"{prefix}[BARRIER_ANALYSIS] all_barriers_count={len(self.barriers)}")
            for b in self.barriers[:15]:
                b.write_to(notes, prefix=prefix + "  ")


@dataclass
class OpenAnalysis:
    """Analysis of the session open"""
    gap_type: GapType
    gap_size: float
    gap_size_atr: float
    open_price: float
    yesterday_close: float
    yesterday_high: float
    yesterday_low: float
    open_vs_ema39: str
    open_vs_vwap: str
    open_vs_yesterday_poc: str
    open_bias: str
    open_narrative: str

    def write_to(self, notes: List[str], prefix: str = "") -> None:
        """Write open analysis to log in parseable format"""
        notes.append(
            f"{prefix}[OPEN] gap_type={self.gap_type.value} gap_size={self.gap_size:.2f} "
            f"gap_atr={self.gap_size_atr:.2f}"
        )
        notes.append(
            f"{prefix}[OPEN] open_price={self.open_price:.2f} yesterday_close={self.yesterday_close:.2f}"
        )
        notes.append(
            f"{prefix}[OPEN] yesterday_high={self.yesterday_high:.2f} "
            f"yesterday_low={self.yesterday_low:.2f}"
        )
        notes.append(
            f"{prefix}[OPEN] vs_ema39={self.open_vs_ema39} vs_vwap={self.open_vs_vwap} "
            f"vs_poc={self.open_vs_yesterday_poc}"
        )
        notes.append(f"{prefix}[OPEN] bias={self.open_bias}")


@dataclass
class StructuralBias:
    """The overall structural bias"""
    bias: DirectionalBias
    confidence: float
    zone_bias: str
    ema_slope_bias: str
    barrier_bias: str
    open_bias: str
    bar_confirmation_bias: str
    longs_allowed: bool
    shorts_allowed: bool
    reason_no_longs: Optional[str]
    reason_no_shorts: Optional[str]
    preferred_direction: str
    narrative: str

    def write_to(self, notes: List[str], prefix: str = "") -> None:
        """Write structural bias to log in parseable format"""
        notes.append(
            f"{prefix}[STRUCTURAL_BIAS] bias={self.bias.value} confidence={self.confidence:.1f} "
            f"preferred={self.preferred_direction}"
        )
        notes.append(
            f"{prefix}[STRUCTURAL_BIAS] zone={self.zone_bias} ema_slope={self.ema_slope_bias} "
            f"barrier={self.barrier_bias} open={self.open_bias} bar={self.bar_confirmation_bias}"
        )
        notes.append(
            f"{prefix}[STRUCTURAL_BIAS] longs_allowed={self.longs_allowed} "
            f"shorts_allowed={self.shorts_allowed}"
        )
        if self.reason_no_longs:
            notes.append(f"{prefix}[STRUCTURAL_BIAS] reason_no_longs={self.reason_no_longs}")
        if self.reason_no_shorts:
            notes.append(f"{prefix}[STRUCTURAL_BIAS] reason_no_shorts={self.reason_no_shorts}")


@dataclass
class MarketStructure:
    """Complete market structure analysis"""
    zone_analysis: ZoneAnalysis
    barrier_analysis: BarrierAnalysis
    open_analysis: OpenAnalysis
    structural_bias: StructuralBias

    ema39: float
    upper_band: float
    lower_band: float
    vwap: float
    session_open: float
    session_high: float
    session_low: float
    body_high: float
    body_low: float

    can_trade_long: bool
    can_trade_short: bool
    preferred_direction: str

    structure_narrative: str
    action_guidance: str

    def write_to(self, notes: List[str], prefix: str = "", include_components: bool = True) -> None:
        """Write market structure to log in parseable format"""
        notes.append(f"{prefix}[MARKET_STRUCTURE] ========================================")

        # Key levels
        notes.append(
            f"{prefix}[STRUCTURE] ema39={self.ema39:.2f} vwap={self.vwap:.2f} "
            f"upper_band={self.upper_band:.2f} lower_band={self.lower_band:.2f}"
        )
        notes.append(
            f"{prefix}[STRUCTURE] session_open={self.session_open:.2f} "
            f"session_high={self.session_high:.2f} session_low={self.session_low:.2f}"
        )
        notes.append(
            f"{prefix}[STRUCTURE] body_high={self.body_high:.2f} body_low={self.body_low:.2f}"
        )

        # Permissions
        notes.append(
            f"{prefix}[STRUCTURE] can_trade_long={self.can_trade_long} "
            f"can_trade_short={self.can_trade_short} preferred={self.preferred_direction}"
        )

        # Components
        if include_components:
            if self.zone_analysis:
                self.zone_analysis.write_to(notes, prefix=prefix)
            if self.barrier_analysis:
                self.barrier_analysis.write_to(notes, prefix=prefix)
            if self.open_analysis:
                self.open_analysis.write_to(notes, prefix=prefix)
            if self.structural_bias:
                self.structural_bias.write_to(notes, prefix=prefix)


# =============================================================================
# ENHANCED TRADE DECISION (with session context)
# =============================================================================

@dataclass
class TradeDecision:
    """
    Consolidated trade decision with session awareness.

    Key enhancements:
    - Session phase tracking (IB, ORB, early session)
    - Impulse/volume confirmation
    - Location awareness (at resistance/support)
    - Phase-adjusted quality
    """
    # Required fields (no defaults) - must come first
    structure_permits: bool
    session_permits: bool
    session_phase: str  # "initial_balance", "early_session", "mid_session", etc.
    direction: str  # "long", "short", "either", "none"
    entry_timing: str  # "now", "wait_trigger", "wait_setup", "none"

    # Optional fields (with defaults)
    session_block_reason: Optional[str] = None

    # THE DEFINITIVE ANSWER
    execute_now: bool = False

    # Action
    action: str = ""

    # Reasoning
    structure_decision: str = ""
    session_decision: str = ""
    bar_decision: str = ""

    # Prices
    trigger_price: Optional[float] = None
    stop_price: Optional[float] = None
    target_price: Optional[float] = None
    stop_barrier: Optional[str] = None
    target_barrier: Optional[str] = None
    risk_reward: Optional[float] = None

    # Rules
    rules_applied: List[str] = field(default_factory=list)
    blocked_by: Optional[str] = None
    exception_applied: Optional[str] = None

    # Reasoning chain
    reasoning_chain: List[str] = field(default_factory=list)

    # Bar analysis details
    setup: Optional[SetupType] = None
    setup_quality: float = 0.0
    adjusted_quality: float = 0.0
    trend: Optional[TrendState] = None
    bar_type: Optional[BarType] = None
    is_extended: bool = False
    at_support: bool = False
    at_resistance: bool = False

    # Session-specific
    ib_high: Optional[float] = None
    ib_low: Optional[float] = None
    ib_complete: bool = False
    ib_extension: str = "none"
    range_spent_pct: float = 0.0
    normalized_ib_range: float = 0.0

    # Enhanced analysis
    impulse_analysis: Optional[ImpulseAnalysis] = None
    volume_analysis: Optional[VolumeAnalysis] = None
    location_analysis: Optional[LocationAnalysis] = None
    two_bar_pattern: Optional[TwoBarAnalysis] = None

    # Phase adjustment
    phase_style: Optional[PhaseTradeStyle] = None
    position_size_mult: float = 1.0
    # Target escalation tracking
    target_escalated: bool = False
    escalation_reason: Optional[str] = None
    original_target: Optional[float] = None
    original_target_barrier: Optional[str] = None

    def __post_init__(self):
        """Compute execute_now from all permissions"""
        self.execute_now = (
            self.structure_permits and
            self.session_permits and
            self.entry_timing == "now"
        )

    def should_execute(self, trigger_as_now: bool = False) -> Tuple[bool, str, str]:
        """THE SINGLE METHOD TO CALL - delegates to direction-specific methods"""
        if self.direction == "long":
            execute, reason = self.should_execute_long(trigger_as_now)
            return execute, "long" if execute else "none", reason
        elif self.direction == "short":
            execute, reason = self.should_execute_short(trigger_as_now)
            return execute, "short" if execute else "none", reason
        elif self.direction == "either":
            # Check both, prefer the one with better setup
            long_ok, long_reason = self.should_execute_long(trigger_as_now)
            short_ok, short_reason = self.should_execute_short(trigger_as_now)
            if long_ok:
                return True, "long", long_reason
            if short_ok:
                return True, "short", short_reason
            return False, "either", "Waiting for directional signal"
        else:
            return False, "none", self.blocked_by or "No trade opportunity"

    def should_execute_long(self, trigger_as_now: bool = False, stock_ofs_decision: OFSDecision = None) -> Tuple[bool, str]:
        """
        Check if a LONG trade should be executed.

        Returns:
            Tuple of (should_execute: bool, reason: str)
        """
        is_long = self.direction == "long"
        # Direction must allow longs
        if self.direction not in ("long", "either"):
            if self.direction == "short":
                return False, "Signal favors short, not long"
            return False, "No directional signal for long"

        # Check for long-specific blocks in rules
        long_blocks = [r for r in self.rules_applied if "LONG" in r and "BLOCK" in r]
        if long_blocks:
            block_reasons = []
            for rule in long_blocks:
                if "RED_BAR" in rule:
                    block_reasons.append("red bar without exception")
                elif "EMA20" in rule:
                    block_reasons.append("price below EMA20")
                elif "VAH" in rule:
                    block_reasons.append("VAH not broken in early session")
                else:
                    block_reasons.append(rule)
            return False, f"Long blocked: {', '.join(block_reasons)}"

        # Structure permission
        if not self.structure_permits:
            reason = self.blocked_by or "Structure does not permit longs"
            # Add specifics if available
            if self.is_extended:
                reason = "Price overextended - no room for long"
            elif self.at_resistance:
                reason = "At resistance - poor long entry"
            return False, reason

        # Session permission
        if not self.session_permits:
            reason = self.session_block_reason or f"Session phase ({self.session_phase}) blocks trading"
            return False, reason

        # Instead of blocking, penalize quality for lack of confirmation
        # Volume gate - check before allowing execution
        if self.volume_analysis:
            vol_conf = self.volume_analysis.confirmation

            if vol_conf == VolumeConfirmation.STRONG_DIVERGENCE:
                return False, "Blocked: volume strongly diverging"

            elif vol_conf == VolumeConfirmation.DIVERGENCE:
                if self.adjusted_quality < 85:
                    return False, f"Blocked: volume diverging (need quality 85+, have {self.adjusted_quality:.0f})"

            elif vol_conf == VolumeConfirmation.NEUTRAL:
                if self.adjusted_quality < 70:
                    return False, f"Blocked: neutral volume (need quality 70+, have {self.adjusted_quality:.0f})"

        else:
            # No volume analysis available - require higher quality
            if self.adjusted_quality < 75:
                return False, f"Blocked: no volume data (need quality 75+, have {self.adjusted_quality:.0f})"




        if self.range_spent_pct > 80:
            if self.adjusted_quality < 75:
                return False, f"Range {self.range_spent_pct:.0f}% spent (need Q:75+)"

        if self.normalized_ib_range > 1.0 and self.phase_style == PhaseTradeStyle.FADE_EXTREMES and self.adjusted_quality < 80:
            return False, f"Normalized IB Range {self.normalized_ib_range:.0f} > 1.0 blocks long"

        # Entry timing
        if self.entry_timing == "now":
            extras = []
            if self.impulse_analysis and self.impulse_analysis.is_impulse:
                extras.append("impulse confirmed")
                extras.append("volume confirms")
            # Actually check volume
            if self.volume_analysis:
                vol_conf = self.volume_analysis.confirmation
                if vol_conf in (VolumeConfirmation.STRONG_CONFIRM, VolumeConfirmation.CONFIRM):
                    extras.append("volume confirms")
                elif vol_conf == VolumeConfirmation.DIVERGENCE:
                    extras.append("volume weak")  # Warning but not blocking
            if self.at_support:
                extras.append("at support")
            extra_str = f" ({', '.join(extras)})" if extras else ""
            return True, f"Long ready - execute{extra_str}"

        if self.entry_timing == "wait_trigger":
            price_str = f" @ {self.trigger_price:.2f}" if self.trigger_price else ""
            if trigger_as_now and self.risk_reward > 1.4:

                fade_extremes = self.phase_style == PhaseTradeStyle.FADE_EXTREMES
                mmr_permits = True
                if stock_ofs_decision is not None:
                    stock_mmr = getattr(stock_ofs_decision, "effective_mmr", None)
                    if stock_mmr is not None and stock_mmr == "DEFENSIVE_CHOP_RISK":
                        mmr_permits = False
                if fade_extremes or not mmr_permits:
                    return False, f"Long trigger hit but not executing due to phase/style{price_str}"
                else:
                    return True, "Long trigger hit - execute"

        if self.entry_timing == "wait_setup":
            return False, "Structure allows long but no setup yet"

        return False, "No long opportunity"

    def should_execute_short(self, trigger_as_now: bool = False, stock_ofs_decision: OFSDecision = None) -> Tuple[bool, str]:
        """
        Check if a SHORT trade should be executed.

        Returns:
            Tuple of (should_execute: bool, reason: str)
        """
        # Direction must allow shorts
        if self.direction not in ("short", "either"):
            if self.direction == "long":
                return False, "Signal favors long, not short"
            return False, "No directional signal for short"

        # Check for short-specific blocks in rules
        short_blocks = [r for r in self.rules_applied if "SHORT" in r and "BLOCK" in r]
        if short_blocks:
            block_reasons = []
            for rule in short_blocks:
                if "VAL" in rule:
                    block_reasons.append("VAL not broken in early session")
                elif "EMA" in rule:
                    block_reasons.append("price above key EMA")
                else:
                    block_reasons.append(rule)
            return False, f"Short blocked: {', '.join(block_reasons)}"

        # Structure permission
        if not self.structure_permits:
            reason = self.blocked_by or "Structure does not permit shorts"
            # Add specifics if available
            if self.is_extended:
                reason = "Price overextended down - no room for short"
            elif self.at_support:
                reason = "At support - poor short entry"
            return False, reason

        # Session permission
        if not self.session_permits:
            reason = self.session_block_reason or f"Session phase ({self.session_phase}) blocks trading"
            return False, reason

        # Quality gate (optional - adjust threshold as needed)
        if self.adjusted_quality < 30:
            return False, f"Short quality too low ({self.adjusted_quality:.0f} < 30)"

            # Volume divergence check
        if self.volume_analysis:
            vol_conf = self.volume_analysis.confirmation
            if vol_conf == VolumeConfirmation.STRONG_DIVERGENCE:
                return False, "Short blocked: volume strongly diverging"
            if vol_conf == VolumeConfirmation.DIVERGENCE and self.adjusted_quality < 70:
                return False, f"Short blocked: volume diverging and quality only {self.adjusted_quality:.0f}"

            # Entry timing
        if self.entry_timing == "now":
            extras = []
            if self.impulse_analysis and self.impulse_analysis.is_impulse:
                extras.append("impulse confirmed")

            # Actually check volume
            if self.volume_analysis:
                vol_conf = self.volume_analysis.confirmation
                if vol_conf in (VolumeConfirmation.STRONG_CONFIRM, VolumeConfirmation.CONFIRM):
                    extras.append("volume confirms")
                elif vol_conf == VolumeConfirmation.DIVERGENCE:
                    extras.append("volume weak")

            if self.at_resistance:
                extras.append("at resistance")

            extra_str = f" ({', '.join(extras)})" if extras else ""
            return True, f"Short ready - execute{extra_str}"

        if self.entry_timing == "wait_trigger":
            if trigger_as_now:
                return True, "Short trigger hit - execute"
            price_str = f" @ {self.trigger_price:.2f}" if self.trigger_price else ""
            return False, f"Wait for short trigger{price_str}"

        if self.entry_timing == "wait_setup":
            return False, "Structure allows short but no setup yet"

        return False, "No short opportunity"

    # Convenience properties
    @property
    def can_go_long(self) -> bool:
        """Quick check if long is viable (not necessarily ready to execute)"""
        return self.direction in ("long", "either") and self.structure_permits

    @property
    def can_go_short(self) -> bool:
        """Quick check if short is viable (not necessarily ready to execute)"""
        return self.direction in ("short", "either") and self.structure_permits

    @property
    def long_ready(self) -> bool:
        """Quick check if long is ready to execute now"""
        execute, _ = self.should_execute_long()
        return execute

    @property
    def short_ready(self) -> bool:
        """Quick check if short is ready to execute now"""
        execute, _ = self.should_execute_short()
        return execute

    def to_dict(self) -> dict:
        """Serialize all fields of TradeDecision to a dict."""
        return {
            "structure_permits": self.structure_permits,
            "session_permits": self.session_permits,
            "session_phase": self.session_phase,
            "direction": self.direction,
            "entry_timing": self.entry_timing,
            "session_block_reason": self.session_block_reason,
            "execute_now": self.execute_now,
            "action": self.action,
            "structure_decision": self.structure_decision,
            "session_decision": self.session_decision,
            "bar_decision": self.bar_decision,
            "trigger_price": self.trigger_price,
            "stop_price": self.stop_price,
            "target_price": self.target_price,
            "stop_barrier": self.stop_barrier,
            "target_barrier": self.target_barrier,
            "risk_reward": self.risk_reward,
            "rules_applied": self.rules_applied,
            "blocked_by": self.blocked_by,
            "exception_applied": self.exception_applied,
            "setup": self.setup.value if self.setup else None,
            "setup_quality": self.setup_quality,
            "adjusted_quality": self.adjusted_quality,
            "trend": self.trend.value if self.trend else None,
            "bar_type": self.bar_type.value if self.bar_type else None,
            "is_extended": self.is_extended,
            "at_support": self.at_support,
            "at_resistance": self.at_resistance,
            "ib_high": self.ib_high,
            "ib_low": self.ib_low,
            "ib_complete": self.ib_complete,
            "ib_extension": self.ib_extension,
            "range_spent_pct": self.range_spent_pct,
            "normalized_ib_range": self.normalized_ib_range,
            "impulse_analysis": asdict(self.impulse_analysis) if self.impulse_analysis else None,
            "volume_analysis": self.volume_analysis.to_dict() if self.volume_analysis else None,
            "location_analysis": asdict(self.location_analysis) if self.location_analysis else None,
            "two_bar_pattern": self.two_bar_pattern.to_dict() if self.two_bar_pattern else None,
            "phase_style": self.phase_style.value if self.phase_style else None,
            "position_size_mult": self.position_size_mult,
            "target_escalated": self.target_escalated,
            "escalation_reason": self.escalation_reason,
            "original_target": self.original_target,
            "original_target_barrier": self.original_target_barrier,
        }

    def __str__(self) -> str:
        execute, direction, reason = self.should_execute()

        phase_emoji = {
            "initial_balance": "🔒",
            "early_session": "⚠️",
            "opening": "🌅",
            "trend": "📈",
            "strong_trend": "🚀",
            "ib_extension": "💥",
            "breakout": "⚡",
            "balance": "⚖️",
            "rotation": "🔄",
            "mean_revert": "↩️",
            "late_session": "⏰",
            "unknown": "❓"
        }.get(self.session_phase, "")

        if execute:
            return f"EXECUTE {direction.upper()} NOW"# {phase_emoji}"
        elif self.structure_permits and self.session_permits:
            if self.entry_timing == "wait_trigger":
                trigger = f" @ {self.trigger_price:.2f}" if self.trigger_price else ""
                return f"WAIT: {direction.upper()}{trigger}"# {phase_emoji}"
            else:
                return f"WATCH: {direction.upper()} - {reason}"# {phase_emoji}"
        elif not self.session_permits:
            return f"SESSION BLOCK: {self.session_block_reason}" # {phase_emoji}"
        else:
            return f"NO TRADE: {reason}"

    def full_summary(self) -> str:
        """Full summary including session context"""
        lines = [str(self)]

        # Session info
        lines.append(f"   Phase: {self.session_phase} (size mult: {self.position_size_mult:.1f}x)")
        if self.ib_complete:
            lines.append(f"   IB: {self.ib_low:.2f} - {self.ib_high:.2f} | Extension: {self.ib_extension}")
        lines.append(f"   Range Spent: {self.range_spent_pct:.0f}%")

        # Quality
        lines.append(f"   Quality: {self.setup_quality:.0f} → {self.adjusted_quality:.0f} (adjusted)")

        # Stop/Target
        if self.stop_price and self.target_price:
            lines.append(f"   Stop: {self.stop_price:.2f}" + (f" ({self.stop_barrier})" if self.stop_barrier else ""))
            lines.append(f"   Target: {self.target_price:.2f}" + (f" ({self.target_barrier})" if self.target_barrier else ""))
            if self.risk_reward:
                lines.append(f"   R:R = 1:{self.risk_reward:.1f}")

        # Enhanced analysis
        if self.impulse_analysis and self.impulse_analysis.is_impulse:
            lines.append(f"   Impulse: {' STRONG' if self.impulse_analysis.is_strong_impulse else ''} {self.impulse_analysis.direction}")
        if self.volume_analysis:
            lines.append(f"   Volume: {self.volume_analysis.confirmation.value}")
        if self.two_bar_pattern and self.two_bar_pattern.pattern != TwoBarPattern.NONE:
            lines.append(f"   Two-Bar: {self.two_bar_pattern.pattern.value} ({self.two_bar_pattern.direction})")

        return "\n".join(lines)

    def write_to(self, notes: List[str], prefix: str = "", include_components: bool = True) -> None:
        """Write trade decision to log in parseable format"""
        notes.append(f"{prefix}[TRADE_DECISION] ========================================")

        # Core decision
        notes.append(
            f"{prefix}[DECISION] execute_now={self.execute_now} direction={self.direction} "
            f"entry_timing={self.entry_timing}"
        )
        notes.append(
            f"{prefix}[DECISION] structure_permits={self.structure_permits} "
            f"session_permits={self.session_permits}"
        )

        # Session context
        phase_style_val = self.phase_style.value if self.phase_style else "none"
        notes.append(
            f"{prefix}[SESSION] phase={self.session_phase} style={phase_style_val} "
            f"size_mult={self.position_size_mult:.2f}"
        )
        if self.ib_high is not None and self.ib_low is not None:
            notes.append(
                f"{prefix}[SESSION] ib_high={self.ib_high:.2f} ib_low={self.ib_low:.2f} "
                f"ib_complete={self.ib_complete} ib_extension={self.ib_extension}"
            )
        notes.append(f"{prefix}[SESSION] range_spent_pct={self.range_spent_pct:.1f}")

        if self.session_block_reason:
            notes.append(f"{prefix}[SESSION] block_reason={self.session_block_reason}")

        # Setup details
        setup_val = self.setup.value if self.setup else "none"
        trend_val = self.trend.value if self.trend else "none"
        bar_type_val = self.bar_type.value if self.bar_type else "none"
        notes.append(
            f"{prefix}[SETUP] type={setup_val} quality={self.setup_quality:.1f} "
            f"adjusted_quality={self.adjusted_quality:.1f}"
        )
        notes.append(f"{prefix}[SETUP] bar_type={bar_type_val} trend={trend_val}")
        notes.append(
            f"{prefix}[SETUP] is_extended={self.is_extended} at_support={self.at_support} "
            f"at_resistance={self.at_resistance}"
        )

        # Prices
        trigger_str = f"{self.trigger_price:.2f}" if self.trigger_price else "none"
        stop_str = f"{self.stop_price:.2f}" if self.stop_price else "none"
        target_str = f"{self.target_price:.2f}" if self.target_price else "none"
        rr_str = f"{self.risk_reward:.2f}" if self.risk_reward else "none"
        notes.append(
            f"{prefix}[PRICES] trigger={trigger_str} stop={stop_str} target={target_str} "
            f"risk_reward={rr_str}"
        )
        if self.stop_barrier:
            notes.append(f"{prefix}[PRICES] stop_barrier={self.stop_barrier}")
        if self.target_barrier:
            notes.append(f"{prefix}[PRICES] target_barrier={self.target_barrier}")

        # Rules
        if self.rules_applied:
            rules_str = ",".join(self.rules_applied)
            notes.append(f"{prefix}[RULES] applied=[{rules_str}]")
        if self.blocked_by:
            notes.append(f"{prefix}[RULES] blocked_by={self.blocked_by}")
        if self.exception_applied:
            notes.append(f"{prefix}[RULES] exception={self.exception_applied}")

        # Enhanced analysis components
        if include_components:
            # Impulse
            if self.impulse_analysis:
                imp = self.impulse_analysis
                notes.append(
                    f"{prefix}[IMPULSE] is_impulse={imp.is_impulse} is_strong={imp.is_strong_impulse} "
                    f"direction={imp.direction}"
                )
                notes.append(
                    f"{prefix}[IMPULSE] range_vs_atr={imp.range_vs_atr:.2f} "
                    # f"body_pct={imp.body_pct:.1f} score={imp.impulse_score:.0f}"
                    f"score={imp.impulse_score:.0f}"
                )

            # Volume
            if self.volume_analysis:
                vol = self.volume_analysis
                notes.append(
                    f"{prefix}[VOLUME] confirmation={vol.confirmation.value} rvol={vol.rvol:.2f} "
                    f"vol_z={vol.vol_z:.2f}"
                )
                # notes.append(
                #     f"{prefix}[VOLUME] delta_proxy={vol.delta_proxy:.0f} "
                #     f"delta_confirms={vol.delta_confirms_direction}"
                # )

            # Location
            if self.location_analysis:
                loc = self.location_analysis
                notes.append(
                    f"{prefix}[LOCATION] at_support={loc.at_support} at_resistance={loc.at_resistance} "
                    f"broke_support={loc.broke_support} broke_resistance={loc.broke_resistance}"
                )
                if loc.nearest_support:
                    notes.append(
                        f"{prefix}[LOCATION] nearest_support={loc.nearest_support:.2f} "
                        f"dist_support_atr={loc.distance_to_support_atr:.2f}"
                    )
                if loc.nearest_resistance:
                    notes.append(
                        f"{prefix}[LOCATION] nearest_resistance={loc.nearest_resistance:.2f} "
                        f"dist_resistance_atr={loc.distance_to_resistance_atr:.2f}"
                    )

            # Two-bar pattern
            if self.two_bar_pattern and self.two_bar_pattern.pattern != TwoBarPattern.NONE:
                tbp = self.two_bar_pattern
                notes.append(
                    f"{prefix}[TWO_BAR] pattern={tbp.pattern.value} direction={tbp.direction} "
                    f"strength={tbp.strength:.0f}"
                )

        # Reasoning chain
        if self.reasoning_chain:
            notes.append(f"{prefix}[REASONING_CHAIN] count={len(self.reasoning_chain)}")
            for i, reason in enumerate(self.reasoning_chain):
                notes.append(f"{prefix}[REASONING] {i+1}. {reason}")

    def compact_write_to(self, notes: List[str]):
        if self.reasoning_chain:
            for i, reason in enumerate(self.reasoning_chain):
                notes.append(f"[REASONING] {i + 1}. {reason}")

            # Prices
            trigger_str = f"{self.trigger_price:.2f}" if self.trigger_price else "none"
            rr_str = f"{self.risk_reward:.2f}" if self.risk_reward else "none"
            notes.append(f"[REASONING] trigger={trigger_str} | risk_reward={rr_str}")

    def to_one_liner(self) -> str:
        """Single line summary for quick logging"""
        setup_val = self.setup.value if self.setup else "none"
        imp_tag = ""
        if self.impulse_analysis and self.impulse_analysis.is_impulse:
            imp_tag = " IMP" + ("!" if self.impulse_analysis.is_strong_impulse else "")
        vol_tag = ""
        if self.volume_analysis:
            vol_tag = f" V:{self.volume_analysis.confirmation.value[:4]}"
        loc_tag = ""
        if self.at_support:
            loc_tag += " @SUP"
        if self.at_resistance:
            loc_tag += " @RES"

        trigger_str = f"@{self.trigger_price:.2f}" if self.trigger_price else ""

        return (
            f"[{self.session_phase}] {self.direction.upper()} {self.entry_timing} "
            f"{trigger_str} | {setup_val} Q:{self.adjusted_quality:.0f}{imp_tag}{vol_tag}{loc_tag}"
        )

    @property
    def can_trade(self) -> bool:
        """Both structure and session must permit"""
        return self.structure_permits and self.session_permits


# =============================================================================
# MARKET STRUCTURE ANALYZER
# =============================================================================

class MarketStructureAnalyzer:
    """
    Analyzes market structure using EMA39 + ATR bands framework.
    Identifies barriers and determines directional bias.
    """

    def __init__(self, config: dict = None):
        self.config = config or {}
        self.band_multiplier = self.config.get('band_multiplier', 4.0)
        self.ema_period = self.config.get('ema_period', 39)
        self.atr_period = self.config.get('atr_period', 12)
        self.min_trade_room = self.config.get('min_trade_room', 0.5)
        self.barrier_tolerance = self.config.get('barrier_tolerance', 0.15)
        self.barrier_break_atr_pct = self.config.get('barrier_break_atr_pct', 0.10)
        self.ib_bars = self.config.get('ib_bars', 3)
        self.bar_timeframe_minutes = self.config.get('bar_timeframe_minutes', 5)

        self.yesterday_high: Optional[float] = None
        self.yesterday_low: Optional[float] = None
        self.yesterday_close: Optional[float] = None
        self.yesterday_poc: Optional[float] = None
        self.yesterday_vah: Optional[float] = None
        self.yesterday_val: Optional[float] = None

        self.band_atr: float = 0.0
        self.ema39: float = 0.0
        self.barriers: List[Barrier] = []

    def set_prior_day(self, high: float, low: float, close: float,
                      poc: float = None, vah: float = None, val: float = None):
        """Set yesterday's levels"""
        self.yesterday_high = high
        self.yesterday_low = low
        self.yesterday_close = close
        self.yesterday_poc = poc
        self.yesterday_vah = vah
        self.yesterday_val = val

    def analyze(self, candles: List, ema39: float, atr: float, daily_atr: float) -> MarketStructure:
        """Main entry: Analyze market structure"""
        if len(candles) < 1:
            return self._empty_structure()

        self.ema39 = ema39 #self._get_ema(candles, ema39)
        self.band_atr = atr #self._get_atr(candles, atr)

        upper_band = self.ema39 + self.band_multiplier * self.band_atr
        lower_band = self.ema39 - self.band_multiplier * self.band_atr

        self.barriers = self._build_barriers(candles, upper_band, lower_band, daily_atr)
        self._update_barrier_status(candles)
        self._check_double_top_bottom(candles)

        zone_analysis = self._analyze_zone(candles[-1], candles, upper_band, lower_band, candles[-1].atr)
        barrier_analysis = self._analyze_barriers(candles)
        open_analysis = self._analyze_open(candles)
        structural_bias = self._determine_bias(zone_analysis, barrier_analysis, open_analysis, candles)

        vwap = candles[-1].vwap if hasattr(candles[-1], 'vwap') and candles[-1].vwap else self.ema39
        session_high = max(c.high for c in candles)
        session_low = min(c.low for c in candles)
        session_open = candles[0].open
        body_high = max(max(c.open, c.close) for c in candles)
        body_low = min(min(c.open, c.close) for c in candles)

        can_long = structural_bias.longs_allowed and zone_analysis.long_has_room
        can_short = structural_bias.shorts_allowed and zone_analysis.short_has_room

        action_guidance = self._generate_guidance(can_long, can_short, structural_bias, zone_analysis)
        structure_narrative = self._generate_narrative(zone_analysis, barrier_analysis, open_analysis, structural_bias)

        return MarketStructure(
            zone_analysis=zone_analysis,
            barrier_analysis=barrier_analysis,
            open_analysis=open_analysis,
            structural_bias=structural_bias,
            ema39=self.ema39,
            upper_band=upper_band,
            lower_band=lower_band,
            vwap=vwap,
            session_open=session_open,
            session_high=session_high,
            session_low=session_low,
            body_high=body_high,
            body_low=body_low,
            can_trade_long=can_long,
            can_trade_short=can_short,
            preferred_direction=structural_bias.preferred_direction,
            structure_narrative=structure_narrative,
            action_guidance=action_guidance
        )

    def _get_ema(self, candles: List, ema39: float = None) -> float:
        if ema39:
            return ema39
        if hasattr(candles[-1], 'ema39') and candles[-1].ema39:
            return candles[-1].ema39
        if hasattr(candles[-1], 'ema50') and candles[-1].ema50:
            return candles[-1].ema50
        return sum(c.close for c in candles) / len(candles)

    def _get_atr(self, candles: List, atr: float = None) -> float:
        if atr:
            return atr
        if hasattr(candles[-1], 'atr') and candles[-1].atr:
            return candles[-1].atr
        if hasattr(candles[-1], 'atr14') and candles[-1].atr14:
            return candles[-1].atr14
        ranges = [c.high - c.low for c in candles[-14:]]
        return sum(ranges) / len(ranges) if ranges else 1.0

    def _build_barriers(self, candles: List, upper_band: float, lower_band: float, daily_atr: float) -> List[Barrier]:
        """Build all barriers"""
        barriers = []
        current_price = candles[-1].close

        barriers.append(Barrier(
            price=self.ema39,
            barrier_type=BarrierType.EMA39,
            strength=BarrierStrength.MODERATE,
            is_resistance=current_price < self.ema39
        ))

        barriers.append(Barrier(
            price=upper_band,
            barrier_type=BarrierType.EMA39_UPPER_BAND,
            strength=BarrierStrength.STRONG,
            is_resistance=True
        ))
        barriers.append(Barrier(
            price=lower_band,
            barrier_type=BarrierType.EMA39_LOWER_BAND,
            strength=BarrierStrength.STRONG,
            is_resistance=False
        ))

        session_high = max(c.high for c in candles)
        session_low = min(c.low for c in candles)
        session_open = candles[0].open
        # Session high/low only become meaningful barriers after 1 hour
        # During early session / IB breakouts, they're just the current move - not barriers
        bars_for_one_hour = 60 // self.bar_timeframe_minutes  # 12 for 5min, 4 for 15min
        # if len(candles) > bars_for_one_hour:
        #     barriers.append(Barrier(
        #         price=session_high,
        #         barrier_type=BarrierType.SESSION_HIGH,
        #         strength=BarrierStrength.UNTESTED,
        #         is_resistance=True
        #     ))
        #     barriers.append(Barrier(
        #         price=session_low,
        #         barrier_type=BarrierType.SESSION_LOW,
        #         strength=BarrierStrength.UNTESTED,
        #         is_resistance=False
        #     ))
        barriers.append(Barrier(
            price=session_open,
            barrier_type=BarrierType.SESSION_OPEN,
            strength=BarrierStrength.MODERATE,
            is_resistance=current_price < session_open
        ))

        if len(candles) > self.ib_bars:
            ib_candles = candles[:self.ib_bars]
            ib_high = max(c.high for c in ib_candles)
            ib_low = min(c.low for c in ib_candles)
            ib_close = ib_candles[-1].close
            ib_open = ib_candles[0].open
            ib_range = ib_high - ib_low
            if ib_close > ib_open:
                barriers.append(Barrier(
                    price=ib_high,
                    barrier_type=BarrierType.IB_HIGH,
                    strength=BarrierStrength.MODERATE,
                    is_resistance=current_price < ib_high
                ))
            else:
                barriers.append(Barrier(
                    price=ib_low,
                    barrier_type=BarrierType.IB_LOW,
                    strength=BarrierStrength.MODERATE,
                    is_resistance=current_price > ib_low
                ))

            # Add IB extension levels as barriers
            # Narrow IB (< 0.4 ATR): only 2x extension matters
            # Wide IB (>= 0.4 ATR): both 1x and 2x extensions matter


            if ib_range > 0 and daily_atr > 1e-9:
                normalized_ib_range = ib_range / daily_atr

                ib_ext_2x_up = ib_high + (ib_range * 2)
                ib_ext_2x_down = ib_low - (ib_range * 2)

                if normalized_ib_range < 0.5:
                    # Narrow IB: only add 2x extensions
                    barriers.append(Barrier(
                        price=ib_ext_2x_up,
                        barrier_type=BarrierType.IB_EXTN_2,
                        strength=BarrierStrength.MODERATE,
                        is_resistance=current_price > ib_ext_2x_up
                    ))
                    barriers.append(Barrier(
                        price=ib_ext_2x_down,
                        barrier_type=BarrierType.IB_EXTN_2,
                        strength=BarrierStrength.MODERATE,
                        is_resistance=current_price > ib_ext_2x_down
                    ))

                else:
                    # Wide IB: add both 1x and 2x extensions
                    ib_ext_1x_up = ib_high + ib_range
                    ib_ext_1x_down = ib_low - ib_range

                    barriers.append(Barrier(
                        price=ib_ext_1x_up,
                        barrier_type=BarrierType.IB_EXTN_1,
                        strength=BarrierStrength.MODERATE,
                        is_resistance=current_price > ib_ext_1x_up
                    ))
                    barriers.append(Barrier(
                        price=ib_ext_1x_down,
                        barrier_type=BarrierType.IB_EXTN_1,
                        strength=BarrierStrength.MODERATE,
                        is_resistance=current_price > ib_ext_1x_down
                    ))
                    barriers.append(Barrier(
                        price=ib_ext_2x_up,
                        barrier_type=BarrierType.IB_EXTN_2,
                        strength=BarrierStrength.MODERATE,
                        is_resistance=current_price > ib_ext_2x_up
                    ))
                    barriers.append(Barrier(
                        price=ib_ext_2x_down,
                        barrier_type=BarrierType.IB_EXTN_2,
                        strength=BarrierStrength.MODERATE,
                        is_resistance=current_price > ib_ext_2x_down
                    ))



        if hasattr(candles[-1], 'vwap') and candles[-1].vwap:
            barriers.append(Barrier(
                price=candles[-1].vwap,
                barrier_type=BarrierType.VWAP,
                strength=BarrierStrength.MODERATE,
                is_resistance=current_price < candles[-1].vwap
            ))

        if self.yesterday_high:
            barriers.append(Barrier(
                price=self.yesterday_high,
                barrier_type=BarrierType.YESTERDAY_HIGH,
                strength=BarrierStrength.STRONG,
                is_resistance=True
            ))
        if self.yesterday_low:
            barriers.append(Barrier(
                price=self.yesterday_low,
                barrier_type=BarrierType.YESTERDAY_LOW,
                strength=BarrierStrength.STRONG,
                is_resistance=False
            ))
        if self.yesterday_poc:
            barriers.append(Barrier(
                price=self.yesterday_poc,
                barrier_type=BarrierType.YESTERDAY_POC,
                strength=BarrierStrength.STRONG,
                is_resistance=current_price < self.yesterday_poc
            ))
        if self.yesterday_vah:
            barriers.append(Barrier(
                price=self.yesterday_vah,
                barrier_type=BarrierType.YESTERDAY_VAH,
                strength=BarrierStrength.MODERATE,
                is_resistance=current_price < self.yesterday_vah
            ))
        if self.yesterday_val:
            barriers.append(Barrier(
                price=self.yesterday_val,
                barrier_type=BarrierType.YESTERDAY_VAL,
                strength=BarrierStrength.MODERATE,
                is_resistance=current_price < self.yesterday_val
            ))

        # body_high = max(max(c.open, c.close) for c in candles)
        # body_low = min(min(c.open, c.close) for c in candles)
        # session_high = max(c.high for c in candles)
        # session_low = min(c.low for c in candles)

        # if body_high < session_high:
        #     barriers.append(Barrier(
        #         price=body_high,
        #         barrier_type=BarrierType.BODY_HIGH,
        #         strength=BarrierStrength.WEAK,
        #         is_resistance=True
        #     ))
        #
        # if body_low > session_low:
        #     barriers.append(Barrier(
        #         price=body_low,
        #         barrier_type=BarrierType.BODY_LOW,
        #         strength=BarrierStrength.WEAK,
        #         is_resistance=False
        #     ))

        return barriers

    def _update_barrier_status(self, candles: List):
        """Update barriers based on price action"""
        atr = candles[-1].atr
        touch_tolerance = atr * self.barrier_tolerance
        break_threshold = atr * self.barrier_break_atr_pct

        # Barrier types that should NEVER flip (anchored reference levels)
        NO_FLIP_BARRIERS = {
            BarrierType.YESTERDAY_HIGH,
            BarrierType.YESTERDAY_LOW,
            BarrierType.YESTERDAY_POC,
            BarrierType.YESTERDAY_VAH,
            BarrierType.YESTERDAY_VAL,
        }

        for barrier in self.barriers:
            for i, candle in enumerate(candles):
                is_inside_bar = False
                if i > 0:
                    prev = candles[i - 1]
                    is_inside_bar = candle.high <= prev.high and candle.low >= prev.low

                is_bullish = candle.close > candle.open
                is_bearish = candle.close < candle.open

                touched_high = abs(candle.high - barrier.price) <= touch_tolerance
                touched_low = abs(candle.low - barrier.price) <= touch_tolerance
                touched_close = abs(candle.close - barrier.price) <= touch_tolerance

                bar_near_barrier = touched_high or touched_low

                # RECLAIM LOGIC - Skip for anchored levels (they don't flip)
                if barrier.broken and barrier.barrier_type not in NO_FLIP_BARRIERS:
                    if barrier.is_resistance and candle.close > barrier.price + break_threshold:
                        # Price reclaimed above - flip back to support
                        barrier.is_resistance = False
                        barrier.strength = BarrierStrength.WEAK
                        barrier.touches = 0
                        barrier.confirmed_by_bar = False
                        barrier.confirmed_by_inside_bar = False
                    elif not barrier.is_resistance and candle.close < barrier.price - break_threshold:
                        # Price reclaimed below - flip back to resistance
                        barrier.is_resistance = True
                        barrier.strength = BarrierStrength.WEAK
                        barrier.touches = 0
                        barrier.confirmed_by_bar = False
                        barrier.confirmed_by_inside_bar = False
                    continue

                # TOUCH DETECTION
                if touched_high or touched_low or touched_close:
                    barrier.touches += 1
                    barrier.last_touch_bar = i

                    range_size = candle.high - candle.low or 0.0001

                    if barrier.is_resistance:
                        upper_wick = candle.high - max(candle.open, candle.close)
                        if upper_wick > range_size * 0.3 and touched_high:
                            barrier.confirmed_by_bar = True
                            barrier.strength = BarrierStrength.CONFIRMED
                    else:
                        lower_wick = min(candle.open, candle.close) - candle.low
                        if lower_wick > range_size * 0.3 and touched_low:
                            barrier.confirmed_by_bar = True
                            barrier.strength = BarrierStrength.CONFIRMED

                # INSIDE BAR CONFIRMATION
                if is_inside_bar and bar_near_barrier:
                    if barrier.is_resistance:
                        if candle.high <= barrier.price + touch_tolerance:
                            if is_bearish:
                                barrier.confirmed_by_inside_bar = True
                                barrier.strength = BarrierStrength.CONFIRMED
                    else:
                        if candle.low >= barrier.price - touch_tolerance:
                            if is_bullish:
                                barrier.confirmed_by_inside_bar = True
                                barrier.strength = BarrierStrength.CONFIRMED

                # BREAK DETECTION - Skip for anchored levels (they don't flip)
                if barrier.barrier_type in NO_FLIP_BARRIERS:
                    # Mark as broken for tracking, but DON'T flip is_resistance
                    if barrier.is_resistance:
                        if candle.close > barrier.price + break_threshold:
                            barrier.broken = True
                            barrier.broken_bar = i
                            # Keep is_resistance = True (stays resistance)
                    else:
                        if candle.close < barrier.price - break_threshold:
                            barrier.broken = True
                            barrier.broken_bar = i
                            # Keep is_resistance = False (stays support)
                    continue

                # Normal break detection with flip for dynamic barriers
                if barrier.is_resistance:
                    if candle.close > barrier.price + break_threshold:
                        barrier.original_resistance = True
                        barrier.broken = True
                        barrier.broken_bar = i
                        barrier.is_resistance = False
                        barrier.strength = BarrierStrength.MODERATE
                        barrier.confirmed_by_bar = False
                        barrier.confirmed_by_inside_bar = False
                        barrier.touches = 0
                else:
                    if candle.close < barrier.price - break_threshold:
                        barrier.original_resistance = False
                        barrier.broken = True
                        barrier.broken_bar = i
                        barrier.is_resistance = True
                        barrier.strength = BarrierStrength.MODERATE
                        barrier.confirmed_by_bar = False
                        barrier.confirmed_by_inside_bar = False
                        barrier.touches = 0

        # STRENGTH UPDATE based on touches (for non-confirmed, non-broken)
        for barrier in self.barriers:
            if not barrier.confirmed_by_bar and not barrier.confirmed_by_inside_bar and not barrier.broken:
                if barrier.touches >= 3:
                    barrier.strength = BarrierStrength.STRONG
                elif barrier.touches >= 2:
                    barrier.strength = BarrierStrength.MODERATE
                elif barrier.touches == 1:
                    barrier.strength = BarrierStrength.WEAK

    def _check_double_top_bottom(self, candles: List):
        """Check for double top/bottom confirmation"""
        atr = candles[-1].atr
        touch_tolerance = atr * self.barrier_tolerance

        for barrier in self.barriers:
            if barrier.barrier_type == BarrierType.BODY_HIGH:
                if barrier.touches >= 2:
                    for i in range(max(0, len(candles) - 5), len(candles)):
                        candle = candles[i]
                        if abs(candle.high - barrier.price) <= touch_tolerance:
                            upper_wick = candle.high - max(candle.open, candle.close)
                            range_size = candle.high - candle.low or 0.0001
                            if upper_wick > range_size * 0.3:
                                barrier.confirmed_by_bar = True
                                barrier.strength = BarrierStrength.CONFIRMED
                                break

            elif barrier.barrier_type == BarrierType.BODY_LOW:
                if barrier.touches >= 2:
                    for i in range(max(0, len(candles) - 5), len(candles)):
                        candle = candles[i]
                        if abs(candle.low - barrier.price) <= touch_tolerance:
                            lower_wick = min(candle.open, candle.close) - candle.low
                            range_size = candle.high - candle.low or 0.0001
                            if lower_wick > range_size * 0.3:
                                barrier.confirmed_by_bar = True
                                barrier.strength = BarrierStrength.CONFIRMED
                                break

    def _analyze_zone(self, current_candle, candles: List, upper_band: float, lower_band: float, atr: float) -> ZoneAnalysis:
        """Analyze which zone price is in"""
        price = current_candle.close

        if price > upper_band:
            zone = Zone.ABOVE_UPPER_BAND
            zone_desc = "OVEREXTENDED UP - Sellers favored"
            zone_favors = "sellers"
        elif price > self.ema39:
            zone = Zone.UPPER_BAND_TO_EMA
            zone_desc = "ABOVE EMA - Buyers control"
            zone_favors = "buyers"
        elif abs(price - self.ema39) <= atr * 0.3:
            zone = Zone.AT_EMA
            zone_desc = "AT EMA - Decision point"
            zone_favors = "neutral"
        elif price > lower_band:
            zone = Zone.EMA_TO_LOWER_BAND
            zone_desc = "BELOW EMA - Sellers control"
            zone_favors = "sellers"
        else:
            zone = Zone.BELOW_LOWER_BAND
            zone_desc = "OVEREXTENDED DOWN - Buyers favored"
            zone_favors = "buyers"

        ema_slope, ema_slope_bias = self._calculate_ema_slope(candles, zone)
        if ema_slope_bias == "bullish":
            zone_desc += f" | EMA39 SLOPE UP"
        elif ema_slope_bias == "bearish":
            zone_desc += f" | EMA39 SLOPE DOWN"

        dist_to_ema = (price - self.ema39) / atr if atr > 0 else 0
        dist_to_upper = (upper_band - price) / atr if atr > 0 else 0
        dist_to_lower = (price - lower_band) / atr if atr > 0 else 0

        long_has_room = dist_to_upper >= self.min_trade_room or (
                    price < self.ema39 and abs(dist_to_ema) >= self.min_trade_room)
        short_has_room = dist_to_lower >= self.min_trade_room or (
                    price > self.ema39 and abs(dist_to_ema) >= self.min_trade_room)

        return ZoneAnalysis(
            zone=zone,
            zone_description=zone_desc,
            ema39=self.ema39,
            ema39_slope=ema_slope,
            ema39_slope_bias=ema_slope_bias,
            upper_band=upper_band,
            lower_band=lower_band,
            atr=atr,
            distance_to_ema=dist_to_ema,
            distance_to_upper_band=dist_to_upper,
            distance_to_lower_band=dist_to_lower,
            zone_favors=zone_favors,
            long_has_room=long_has_room,
            short_has_room=short_has_room
        )

    def _calculate_ema_slope(self, candles: List, zone: Zone) -> Tuple[float, str]:
        if len(candles) < 3:
            return 0.0, "flat"

        values = []
        last_atr = None

        for c in candles[-10:]:
            ema20 = getattr(c, 'ema20', None)
            atr = getattr(c, 'atr', None) or getattr(c, 'atr12', None)

            if ema20 is None or atr is None:
                continue

            last_atr = atr  # Keep track of most recent

            if zone in [Zone.UPPER_BAND_TO_EMA, Zone.ABOVE_UPPER_BAND]:
                values.append(ema20 + 2 * atr)
            elif zone in [Zone.EMA_TO_LOWER_BAND, Zone.BELOW_LOWER_BAND]:
                values.append(ema20 - 2 * atr)
            else:  # AT_EMA
                values.append(ema20)

        if len(values) < 3 or last_atr is None:
            return self._calculate_ema39_slope_fallback(candles, last_atr or candles[-1].atr)

        slope = (values[-1] - values[0]) / len(values)
        slope_normalized = slope / last_atr if last_atr > 0 else 0

        threshold = self.config.get('slope_threshold', 0.035)
        if slope_normalized > threshold:
            return slope, "bullish"
        elif slope_normalized < -threshold:
            return slope, "bearish"
        return slope, "flat"

    def _get_ema39_slope(self, candles: List) -> Optional[float]:
        """Helper to get EMA39 slope from candles"""
        if hasattr(candles[-1], 'ema39_slope') and candles[-1].ema39_slope:
            return candles[-1].ema39_slope

        ema_values = []

        for c in candles[-10:]:
            if hasattr(c, 'ema39') and c.ema39:
                ema_values.append(c.ema39)
            elif hasattr(c, 'ema50') and c.ema50:
                ema_values.append(c.ema50)

        if len(ema_values) < 3:
            return None

        return (ema_values[-1] - ema_values[0]) / len(ema_values)

    def _calculate_ema39_slope_fallback(self, candles: List, atr: float) -> Tuple[float, str]:
        """Fallback to EMA39 slope when EMA20 not available"""
        slope = self._get_ema39_slope(candles)
        if slope is None:
            return 0.0, "flat"

        slope_normalized = slope / atr if atr > 0 else 0
        threshold = self.config.get('slope_threshold', 0.02)

        if slope_normalized > threshold:
            return slope, "bullish"
        elif slope_normalized < -threshold:
            return slope, "bearish"
        return slope, "flat"

    def _analyze_barriers(self, candles: List) -> BarrierAnalysis:
        """Analyze all barriers"""
        price = candles[-1].close
        atr = candles[-1].atr
        resistance = [b for b in self.barriers if b.is_resistance and not b.broken]
        support = [b for b in self.barriers if not b.is_resistance and not b.broken]

        resistance.sort(key=lambda b: b.price - price)
        support.sort(key=lambda b: price - b.price)

        nearest_resistance = resistance[0] if resistance else None
        nearest_support = support[0] if support else None

        dist_to_resistance = ((nearest_resistance.price - price) / atr
                              if nearest_resistance and atr > 0 else 999)
        dist_to_support = ((price - nearest_support.price) / atr
                           if nearest_support and atr > 0 else 999)
        all_resistance_above = [b for b in self.barriers if b.is_resistance and b.price > price]
        all_support_below = [b for b in self.barriers if not b.is_resistance and b.price < price]

        all_resistance_above.sort(key=lambda b: b.price)
        all_support_below.sort(key=lambda b: -b.price)  # highest support first

        def is_active(b: Barrier) -> bool:
            if b.barrier_type in [BarrierType.SESSION_HIGH, BarrierType.SESSION_LOW,
                                  BarrierType.BODY_HIGH, BarrierType.BODY_LOW]:
                return b.confirmed_by_bar or b.confirmed_by_inside_bar
            return b.confirmed_by_bar or b.confirmed_by_inside_bar or b.touches >= 2

        active_resistance = [b for b in resistance if is_active(b)]
        active_support = [b for b in support if is_active(b)]

        recently_broken = [b for b in self.barriers if b.broken and
                           b.broken_bar is not None and b.broken_bar >= len(candles) - 5]

        resistance_cluster = self._find_cluster(resistance, price, atr)
        support_cluster = self._find_cluster(support, price, atr)

        return BarrierAnalysis(
            current_price=price,
            barriers=self.barriers,
            nearest_resistance=nearest_resistance,
            nearest_support=nearest_support,
            distance_to_nearest_resistance=dist_to_resistance,
            distance_to_nearest_support=dist_to_support,
            active_resistance=active_resistance,
            active_support=active_support,
            recently_broken=recently_broken,
            resistance_cluster=resistance_cluster,
            support_cluster=support_cluster,
            all_resistance_above=all_resistance_above,
            all_support_below=all_support_below
        )

    def _find_cluster(self, barriers: List[Barrier], reference_price: float, atr: float) -> Optional[Tuple[float, float]]:
        if len(barriers) < 2:
            return None

        cluster_threshold = atr * 0.5

        for i, b1 in enumerate(barriers):
            cluster = [b1.price]
            for b2 in barriers[i + 1:]:
                if abs(b2.price - b1.price) <= cluster_threshold:
                    cluster.append(b2.price)

            if len(cluster) >= 2:
                return (min(cluster), max(cluster))

        return None

    def _analyze_open(self, candles: List) -> OpenAnalysis:
        """Analyze the session open"""
        open_price = candles[0].open
        atr = candles[-1].atr
        if self.yesterday_close is None:
            gap_type = GapType.NO_GAP
            gap_size = 0
            gap_size_atr = 0
        else:
            gap_size = open_price - self.yesterday_close
            gap_size_atr = gap_size / atr if atr > 0 else 0

            if self.yesterday_high and open_price > self.yesterday_high:
                gap_type = GapType.GAP_UP_ABOVE_RANGE
            elif gap_size > atr * 0.3:
                gap_type = GapType.GAP_UP_IN_RANGE
            elif self.yesterday_low and open_price < self.yesterday_low:
                gap_type = GapType.GAP_DOWN_BELOW_RANGE
            elif gap_size < -atr * 0.3:
                gap_type = GapType.GAP_DOWN_IN_RANGE
            else:
                gap_type = GapType.NO_GAP

        open_vs_ema = "above" if open_price > self.ema39 else "below" if open_price < self.ema39 else "at"

        vwap = candles[-1].vwap if hasattr(candles[-1], 'vwap') and candles[-1].vwap else self.ema39
        open_vs_vwap = "above" if open_price > vwap else "below" if open_price < vwap else "at"

        open_vs_poc = "at"
        if self.yesterday_poc:
            open_vs_poc = "above" if open_price > self.yesterday_poc else "below" if open_price < self.yesterday_poc else "at"

        if gap_type in [GapType.GAP_UP_ABOVE_RANGE, GapType.GAP_UP_IN_RANGE]:
            open_bias = "bullish"
        elif gap_type in [GapType.GAP_DOWN_BELOW_RANGE, GapType.GAP_DOWN_IN_RANGE]:
            open_bias = "bearish"
        else:
            open_bias = "neutral"

        gap_desc = {
            GapType.GAP_UP_ABOVE_RANGE: "Gap UP above range",
            GapType.GAP_UP_IN_RANGE: "Gap UP in range",
            GapType.NO_GAP: "No gap",
            GapType.GAP_DOWN_IN_RANGE: "Gap DOWN in range",
            GapType.GAP_DOWN_BELOW_RANGE: "Gap DOWN below range"
        }.get(gap_type, "")

        open_narrative = f"{gap_desc} | Open {open_vs_ema} EMA"

        return OpenAnalysis(
            gap_type=gap_type,
            gap_size=gap_size if self.yesterday_close else 0,
            gap_size_atr=gap_size_atr,
            open_price=open_price,
            yesterday_close=self.yesterday_close or 0,
            yesterday_high=self.yesterday_high or 0,
            yesterday_low=self.yesterday_low or 0,
            open_vs_ema39=open_vs_ema,
            open_vs_vwap=open_vs_vwap,
            open_vs_yesterday_poc=open_vs_poc,
            open_bias=open_bias,
            open_narrative=open_narrative
        )

    def _analyze_recent_bar_bias(self, candles: List) -> str:
        if len(candles) < 3:
            return "neutral"

        recent = candles[-5:] if len(candles) >= 5 else candles

        bull_bars = sum(1 for c in recent if c.close > c.open)
        bear_bars = len(recent) - bull_bars

        last = candles[-1]
        upper_wick = last.high - max(last.open, last.close)
        lower_wick = min(last.open, last.close) - last.low
        range_size = last.high - last.low or 0.0001

        if lower_wick / range_size > 0.4:
            return "bullish"
        if upper_wick / range_size > 0.4:
            return "bearish"

        if bull_bars > bear_bars + 1:
            return "bullish"
        elif bear_bars > bull_bars + 1:
            return "bearish"

        return "neutral"

    def _determine_bias(self, zone: ZoneAnalysis, barriers: BarrierAnalysis,
                        open_analysis: OpenAnalysis, candles: List) -> StructuralBias:
        """Determine structural bias"""

        zone_bias = zone.zone_favors
        ema_slope_bias = zone.ema39_slope_bias

        if barriers.distance_to_nearest_resistance < 0.5:
            barrier_bias = "resistance_near"
        elif barriers.distance_to_nearest_support < 0.5:
            barrier_bias = "support_near"
        elif barriers.active_resistance and not barriers.active_support:
            barrier_bias = "bearish"
        elif barriers.active_support and not barriers.active_resistance:
            barrier_bias = "bullish"
        else:
            barrier_bias = "neutral"

        open_bias = open_analysis.open_bias
        bar_bias = self._analyze_recent_bar_bias(candles)

        bullish_votes = 0
        bearish_votes = 0

        if zone_bias == "buyers":
            bullish_votes += 2
        elif zone_bias == "sellers":
            bearish_votes += 2

        if ema_slope_bias == "bullish":
            bullish_votes += 2
        elif ema_slope_bias == "bearish":
            bearish_votes += 2

        if barrier_bias == "bullish":
            bullish_votes += 1
        elif barrier_bias == "bearish":
            bearish_votes += 1
        elif barrier_bias == "resistance_near":
            bearish_votes += 1
        elif barrier_bias == "support_near":
            bullish_votes += 1

        if open_bias == "bullish":
            bullish_votes += 1
        elif open_bias == "bearish":
            bearish_votes += 1

        if bar_bias == "bullish":
            bullish_votes += 1
        elif bar_bias == "bearish":
            bearish_votes += 1

        if bullish_votes >= bearish_votes + 4:
            bias = DirectionalBias.STRONG_LONG
        elif bullish_votes >= bearish_votes + 2:
            bias = DirectionalBias.LONG
        elif bearish_votes >= bullish_votes + 4:
            bias = DirectionalBias.STRONG_SHORT
        elif bearish_votes >= bullish_votes + 2:
            bias = DirectionalBias.SHORT
        else:
            bias = DirectionalBias.NEUTRAL

        confidence = (abs(bullish_votes - bearish_votes) / max(bullish_votes + bearish_votes, 1)) * 100

        longs_allowed = True
        shorts_allowed = True
        reason_no_longs = None
        reason_no_shorts = None

        if zone.zone == Zone.ABOVE_UPPER_BAND:
            longs_allowed = False
            reason_no_longs = "Price above upper band - overextended"
        elif zone.zone == Zone.BELOW_LOWER_BAND:
            shorts_allowed = False
            reason_no_shorts = "Price below lower band - overextended"

        # if ema_slope_bias == "bearish" and zone.zone in [Zone.EMA_TO_LOWER_BAND, Zone.BELOW_LOWER_BAND] :
        #     if zone_bias == "sellers":
        #         longs_allowed = False
        #         reason_no_longs = "EMA39 sloping DOWN with price below - sellers control"

        if ema_slope_bias == "bullish" and zone.zone in [Zone.UPPER_BAND_TO_EMA, Zone.ABOVE_UPPER_BAND]:
            if zone_bias == "buyers":
                shorts_allowed = False
                reason_no_shorts = "EMA39 sloping UP with price above - buyers control"

        if not zone.long_has_room:
            longs_allowed = False
            reason_no_longs = reason_no_longs or "Not enough room for long"
        if not zone.short_has_room:
            shorts_allowed = False
            reason_no_shorts = reason_no_shorts or "Not enough room for short"

        if longs_allowed and not shorts_allowed:
            preferred = "long"
        elif shorts_allowed and not longs_allowed:
            preferred = "short"
        elif longs_allowed and shorts_allowed:
            if bias in [DirectionalBias.STRONG_LONG, DirectionalBias.LONG]:
                preferred = "long"
            elif bias in [DirectionalBias.STRONG_SHORT, DirectionalBias.SHORT]:
                preferred = "short"
            else:
                preferred = "either"
        else:
            preferred = "none"
            bias = DirectionalBias.NO_TRADE

        narrative = f"Zone: {zone_bias} | EMA: {ema_slope_bias} | Barriers: {barrier_bias}"
        if reason_no_longs:
            narrative += f" |  Longs: {reason_no_longs}"
        if reason_no_shorts:
            narrative += f" |  Shorts: {reason_no_shorts}"

        return StructuralBias(
            bias=bias,
            confidence=confidence,
            zone_bias=zone_bias,
            ema_slope_bias=ema_slope_bias,
            barrier_bias=barrier_bias,
            open_bias=open_bias,
            bar_confirmation_bias=bar_bias,
            longs_allowed=longs_allowed,
            shorts_allowed=shorts_allowed,
            reason_no_longs=reason_no_longs,
            reason_no_shorts=reason_no_shorts,
            preferred_direction=preferred,
            narrative=narrative
        )

    def _generate_guidance(self, can_long: bool, can_short: bool,
                           bias: StructuralBias, zone: ZoneAnalysis) -> str:
        if not can_long and not can_short:
            return "NO TRADE: Structure does not support either direction"
        if can_long and not can_short:
            return f"LONGS ONLY: Target {zone.upper_band:.2f}"
        if can_short and not can_long:
            return f"SHORTS ONLY: Target {zone.lower_band:.2f}"
        if bias.preferred_direction == "long":
            return "PREFER LONGS: Structure favors longs"
        elif bias.preferred_direction == "short":
            return "PREFER SHORTS: Structure favors shorts"
        return "️NEUTRAL: Both directions possible"

    def _generate_narrative(self, zone: ZoneAnalysis, barriers: BarrierAnalysis,
                            open_analysis: OpenAnalysis, bias: StructuralBias) -> str:
        lines = [
            f"ZONE: {zone.zone_description}",
            f"EMA39: {zone.ema39:.2f} | Slope: {zone.ema39_slope_bias}",
            f"Bands: {zone.lower_band:.2f} - {zone.upper_band:.2f}",
            f"OPEN: {open_analysis.open_narrative}",
            f"BIAS: {bias.narrative}"
        ]

        if barriers.nearest_resistance:
            lines.append(f"Nearest R: {barriers.nearest_resistance}")
        if barriers.nearest_support:
            lines.append(f"Nearest S: {barriers.nearest_support}")

        return " | ".join(lines)

    def _empty_structure(self) -> MarketStructure:
        return MarketStructure(
            zone_analysis=None,
            barrier_analysis=None,
            open_analysis=None,
            structural_bias=None,
            ema39=0,
            upper_band=0,
            lower_band=0,
            vwap=0,
            session_open=0,
            session_high=0,
            session_low=0,
            body_high=0,
            body_low=0,
            can_trade_long=False,
            can_trade_short=False,
            preferred_direction="none",
            structure_narrative="Insufficient data",
            action_guidance="No data"
        )


# =============================================================================
# STOP/TARGET CALCULATION
# =============================================================================

"""
Modified calculate_stop_target function with projected day high/low capping.

Key changes:
1. Added projected_day_low_min parameter for shorts
2. For LONGS: Cap target at projected_day_high_max if target exceeds it
3. For SHORTS: Cap target at projected_day_low_min if target goes below it
4. Track capping in escalation_reason for logging
"""


def calculate_stop_target(
        direction: str,
        current_price: float,
        barriers: List[Barrier],
        atr: float,
        config: Dict = None,
        # NEW: Session-aware parameters
        session_style: str = None,
        volume_confirmation: str = None,
        ib_bias: str = None,
        # NEW: Dynamic target aggressiveness parameters
        setup_type: str = None,
        impulse_strength: float = None,
        cd_momentum: str = None,
        range_expansion: bool = False,
        range_spent_pct: float = None,
        normalized_ib_range: float = None,
        projected_day_high_min: float = 0.0,
        projected_day_high_max: float = 0.0,
        projected_day_low_min: float = 0.0,  # NEW: Added for shorts
        projected_day_low_max: float = 0.0,  # NEW: Added for completeness
) -> Dict:
    """
    Calculate stop and target based on barriers with dynamic target selection.

    NEW: Target capping at projected day extremes
    - For longs: target_price will not exceed projected_day_high_max
    - For shorts: target_price will not go below projected_day_low_min

    Target aggressiveness is determined by a scoring system:
    - STRONG mode: Skip weak barriers, aim for major barriers (yesterday_high, etc.)
    - MODERATE mode: Skip very close barriers, use decent targets
    - WEAK mode: Use nearest target (conservative, for fades)

    Scoring factors:
    - Volume: strong_confirm (+2), confirm (+1), divergence (-2)
    - Setup: reversal/breakout (+1), fade/inside_bar (-1)
    - Impulse: RvA >= 1.5 (+1), < 1.0 (-1)
    - IB aligned: yes (+1), opposing (-1)
    - Session style: aggressive_breakout (+1), fade_extremes (-1)
    - CD momentum: strong_buying/selling (+1)

    Score thresholds:
    - Score >= 3 → STRONG (min 1.0 ATR, skip weak barriers)
    - Score >= 1 → MODERATE (min 0.6 ATR)
    - Score < 1 → WEAK (min 0.3 ATR)
    """
    config = config or {}
    stop_buffer = atr * config.get('stop_buffer_atr_pct', 0.10)

    # Default return for invalid inputs
    empty_result = {
        "stop_price": None,
        "target_price": None,
        "stop_barrier": None,
        "target_barrier": None,
        "risk_reward": None,
        "long_targets": [],
        "short_targets": [],
        "target_escalated": False,
        "escalation_reason": None,
        "original_target": None,
        "original_target_barrier": None,
    }

    if not barriers or direction not in ["long", "short"]:
        return empty_result

    range_spent_pct = range_spent_pct if range_spent_pct is not None else 0.0
    range_expansion = range_expansion if range_expansion is not None else False
    is_conservative = (range_spent_pct > 50 and not range_expansion and normalized_ib_range > 0.4)
    # Build support/resistance lists (excluding IB high/low as direct barriers)
    # Store (price, BarrierType enum) tuples for type checking
    support = [
        (b.price, b.barrier_type)
        for b in barriers
        if not b.is_resistance
           and b.price < current_price
           and b.barrier_type not in (BarrierType.IB_LOW, BarrierType.IB_HIGH)
    ]
    resistance = [
        (b.price, b.barrier_type)
        for b in barriers
        if b.is_resistance
           and b.price > current_price
           and b.barrier_type not in (BarrierType.IB_LOW, BarrierType.IB_HIGH)
    ]

    # Sort by distance from current price
    support.sort(key=lambda x: current_price - x[0])
    resistance.sort(key=lambda x: x[0] - current_price)

    # Extract sorted prices into flat lists
    long_targets = [price for price, _ in resistance]
    short_targets = [price for price, _ in support]

    # =========================================================================
    # DYNAMIC TARGET AGGRESSIVENESS SCORING
    # =========================================================================

    # Build barrier type sets based on their assigned strength
    WEAK_BARRIER_TYPES = {b.barrier_type for b in barriers if b.strength == BarrierStrength.WEAK}
    MODERATE_BARRIER_TYPES = {b.barrier_type for b in barriers if b.strength == BarrierStrength.MODERATE}
    STRONG_BARRIER_TYPES = {b.barrier_type for b in barriers if
                            b.strength in (BarrierStrength.STRONG, BarrierStrength.CONFIRMED)}

    # Calculate aggressiveness score
    target_score = 0
    score_reasons = []

    # Volume factor (+2 strong, +1 confirm, -2 divergence)
    if volume_confirmation == "strong_confirm":
        target_score += 2
        score_reasons.append("vol_strong+2")
    elif volume_confirmation == "confirm":
        target_score += 1
        score_reasons.append("vol_confirm+1")
    elif volume_confirmation in ("divergence", "strong_divergence"):
        target_score -= 2
        score_reasons.append("vol_div-2")

    # Setup type factor (+1 for specific setups, -1 for inside_bar/fade)
    if setup_type:
        setup_lower = setup_type.lower()
        positive_setups = {
            "pullback_long", "pullback_short",
            "breakout_long", "breakout_short",
            "reversal_long", "reversal_short",
            "continuation_long", "continuation_short",
            "two_bar_reversal_long", "two_bar_reversal_short"
        }
        negative_setups = {
            "inside_bar_long", "inside_bar_short"
        }
        if setup_lower in positive_setups:
            target_score += 1
            score_reasons.append(f"setup_{setup_lower}+1")
        elif setup_lower in negative_setups:
            target_score -= 1
            score_reasons.append(f"setup_{setup_lower}-1")

    # Impulse strength factor (+1 if >= 1.5, -1 if < 1.0)
    if impulse_strength is not None:
        if impulse_strength >= 1.5:
            target_score += 1
            score_reasons.append(f"impulse{impulse_strength:.1f}+1")
        elif impulse_strength < 1.0:
            target_score -= 1
            score_reasons.append(f"impulse{impulse_strength:.1f}-1")

    # IB alignment factor
    ib_aligned = False
    if direction == "long" and ib_bias in ("strong_bullish", "bullish"):
        ib_aligned = True
        target_score += 1
        score_reasons.append("ib_aligned+1")
    elif direction == "short" and ib_bias in ("strong_bearish", "bearish"):
        ib_aligned = True
        target_score += 1
        score_reasons.append("ib_aligned+1")
    elif ib_bias:
        # IB opposes direction
        if direction == "long" and ib_bias in ("strong_bearish", "bearish"):
            target_score -= 1
            score_reasons.append("ib_opposes-1")
        elif direction == "short" and ib_bias in ("strong_bullish", "bullish"):
            target_score -= 1
            score_reasons.append("ib_opposes-1")

    # Session style factor
    if session_style == "aggressive_breakout":
        target_score += 1
        score_reasons.append("style_aggr+1")
    elif session_style == "fade_extremes":
        target_score -= 1
        score_reasons.append("style_fade-1")

    # CD momentum factor
    if cd_momentum:
        cd_lower = cd_momentum.lower()
        if "strong" in cd_lower:
            target_score += 1
            score_reasons.append("cd_strong+1")

    # Determine target mode based on score
    if target_score >= 3:
        target_mode = "strong"
        min_target_atr = 1.0
        skip_weak_barriers = True
    elif target_score >= 1:
        target_mode = "moderate"
        min_target_atr = 0.6
        skip_weak_barriers = False
    else:
        target_mode = "weak"
        min_target_atr = 0.3
        skip_weak_barriers = False

    min_target_distance = atr * min_target_atr

    # Volume surge can further boost for strong/moderate modes
    volume_is_strong = volume_confirmation in ("strong_confirm", "confirm")
    if volume_is_strong and target_mode in ("strong", "moderate"):
        min_target_distance *= config.get('volume_surge_target_boost', 1.2)

    # =========================================================================
    # SELECT STOP AND TARGET
    # =========================================================================

    stop_price = None
    target_price = None
    stop_barrier = None
    target_barrier = None
    target_escalated = False
    escalation_reason = None
    original_target = None
    original_target_barrier = None

    if direction == "long":
        # Stop: nearest support (unchanged)
        if support:
            stop_price = support[0][0] - stop_buffer
            stop_barrier = support[0][1].value  # Convert enum to string

        # Target: dynamic selection based on score
        if resistance:
            # Store original (nearest) target for logging
            original_target = resistance[0][0]
            original_target_barrier = resistance[0][1]  # Keep as enum for comparison

            # Find first target that meets criteria
            target_idx = 0
            for i, (price, barrier_type) in enumerate(resistance):
                target_distance = price - current_price

                # In strong mode, skip weak barriers even if they meet distance
                if skip_weak_barriers and barrier_type in WEAK_BARRIER_TYPES:
                    # Check if there's a strong barrier within reasonable range (2.5x distance)
                    has_better_target = False
                    for j, (p2, bt2) in enumerate(resistance[i + 1:], i + 1):
                        if bt2 in STRONG_BARRIER_TYPES and (p2 - current_price) <= target_distance * 2.5:
                            has_better_target = True
                            break
                    if has_better_target:
                        continue  # Skip this weak barrier

                if target_distance >= min_target_distance:
                    target_idx = i
                    break
                # If we've checked all and none meet minimum, use the furthest
                if i == len(resistance) - 1:
                    target_idx = i

            target_price = resistance[target_idx][0]
            target_barrier = resistance[target_idx][1].value  # Convert enum to string

            # ================================================================
            # NEW: Cap target at projected_day_high_max for LONGS
            # ================================================================
            projected_max = (projected_day_high_max if normalized_ib_range > 0.4 else max(projected_day_high_max, target_price ))
            projected_day_high = projected_day_high_min if is_conservative else projected_max
            if projected_day_high > 0 and target_price > projected_day_high and projected_day_high > current_price:
                original_uncapped_target = target_price
                original_uncapped_barrier = target_barrier
                target_price = projected_day_high
                target_barrier = f"projected_day_high(was:{original_uncapped_barrier})"
                target_escalated = True
                cap_reason = f"capped_at_projected_high={projected_day_high:.2f}(was:{original_uncapped_target:.2f})"

                if escalation_reason:
                    escalation_reason += f" | {cap_reason}"
                else:
                    escalation_reason = cap_reason

            # Check if we escalated (due to barrier skipping)
            if target_idx > 0 or (skip_weak_barriers and original_target_barrier in WEAK_BARRIER_TYPES):
                target_escalated = True
                reasons = []
                reasons.append(f"mode={target_mode}(score={target_score})")
                if skip_weak_barriers and original_target_barrier in WEAK_BARRIER_TYPES:
                    reasons.append(f"skipped_weak={original_target_barrier.value}")
                if volume_is_strong:
                    reasons.append("volume=strong")
                if ib_aligned:
                    reasons.append("ib_aligned")
                reasons.append(f"min_dist={min_target_distance:.2f}")
                reasons.append(f"orig={original_target:.2f}({original_target_barrier.value})")
                base_escalation = " | ".join(reasons)
                if escalation_reason:
                    escalation_reason = f"{base_escalation} | {escalation_reason}"
                else:
                    escalation_reason = base_escalation

    elif direction == "short":
        # Stop: nearest resistance (unchanged)
        if resistance:
            stop_price = resistance[0][0] + stop_buffer
            stop_barrier = resistance[0][1].value  # Convert enum to string

        # Target: dynamic selection based on score
        if support:
            # Store original (nearest) target for logging
            original_target = support[0][0]
            original_target_barrier = support[0][1]  # Keep as enum for comparison

            # Find first target that meets criteria
            target_idx = 0
            for i, (price, barrier_type) in enumerate(support):
                target_distance = current_price - price

                # In strong mode, skip weak barriers even if they meet distance
                if skip_weak_barriers and barrier_type in WEAK_BARRIER_TYPES:
                    # Check if there's a strong barrier within reasonable range (2.5x distance)
                    has_better_target = False
                    for j, (p2, bt2) in enumerate(support[i + 1:], i + 1):
                        if bt2 in STRONG_BARRIER_TYPES and (current_price - p2) <= target_distance * 2.5:
                            has_better_target = True
                            break
                    if has_better_target:
                        continue  # Skip this weak barrier

                if target_distance >= min_target_distance:
                    target_idx = i
                    break
                # If we've checked all and none meet minimum, use the furthest
                if i == len(support) - 1:
                    target_idx = i

            target_price = support[target_idx][0]
            target_barrier = support[target_idx][1].value  # Convert enum to string

            # ================================================================
            # NEW: Cap target at projected_day_low_min for SHORTS
            # ================================================================
            projected_day_low = projected_day_low_max if is_conservative else projected_day_low_min
            if projected_day_low > 0 and target_price < projected_day_low:
                original_uncapped_target = target_price
                original_uncapped_barrier = target_barrier
                target_price = projected_day_low
                target_barrier = f"projected_day_low(was:{original_uncapped_barrier})"
                target_escalated = True
                cap_reason = f"capped_at_projected_low={projected_day_low:.2f}(was:{original_uncapped_target:.2f})"  # FIXED
                if escalation_reason:
                    escalation_reason += f" | {cap_reason}"
                else:
                    escalation_reason = cap_reason

            # Check if we escalated (due to barrier skipping)
            if target_idx > 0 or (skip_weak_barriers and original_target_barrier in WEAK_BARRIER_TYPES):
                target_escalated = True
                reasons = []
                reasons.append(f"mode={target_mode}(score={target_score})")
                if skip_weak_barriers and original_target_barrier in WEAK_BARRIER_TYPES:
                    reasons.append(f"skipped_weak={original_target_barrier.value}")
                if volume_is_strong:
                    reasons.append("volume=strong")
                if ib_aligned:
                    reasons.append("ib_aligned")
                reasons.append(f"min_dist={min_target_distance:.2f}")
                reasons.append(f"orig={original_target:.2f}({original_target_barrier.value})")
                base_escalation = " | ".join(reasons)
                if escalation_reason:
                    escalation_reason = f"{base_escalation} | {escalation_reason}"
                else:
                    escalation_reason = base_escalation

    # =========================================================================
    # CALCULATE RISK/REWARD
    # =========================================================================

    risk_reward = None
    if stop_price and target_price:
        if direction == "long":
            risk = current_price - stop_price
            reward = target_price - current_price
        else:
            risk = stop_price - current_price
            reward = current_price - target_price
        if risk > 0:
            risk_reward = round(reward / risk, 2)

    return {
        "stop_price": round(stop_price, 2) if stop_price else None,
        "target_price": round(target_price, 2) if target_price else None,
        "stop_barrier": stop_barrier,
        "target_barrier": target_barrier,
        "risk_reward": risk_reward,
        "long_targets": long_targets,
        "short_targets": short_targets,
        # NEW: Escalation tracking
        "target_escalated": target_escalated,
        "escalation_reason": escalation_reason,
        "original_target": round(original_target, 2) if original_target else None,
        "original_target_barrier": original_target_barrier.value if original_target_barrier else None,
        # NEW: Target mode info
        "target_mode": target_mode,
        "target_score": target_score,
        "score_reasons": score_reasons,
    }


# =============================================================================
# DEFAULT CONFIGURATION
# =============================================================================

DEFAULT_CONFIG = {
    'vah_break_atr_pct': 0.10,
    'val_break_atr_pct': 0.10,
    'rejection_wick_pct': 0.50,
    'pullback_max_bars': 2,
    'stop_buffer_atr_pct': 0.10,
    'min_risk_reward': 1.5,
    'require_vah_val_early': True,
    'barrier_break_atr_pct': 0.10,
    'session_config': 'orb_15min',
    'volume_surge_target_boost': 1.3,    # Boost min target distance when volume surging
    'ib_aligned_target_boost': 1.1,      # Boost when IB bias aligns with direction
}


# =============================================================================
# INTEGRATED ANALYZER CLASS
# =============================================================================

class IntegratedAnalyzer:
    """
    Combines MarketStructureAnalyzer + SessionAwareBarAnalyzer
    with persistent state across scans.
    """

    def __init__(self, bar_timeframe_minutes: int, config: Dict = None):
        self.config = {**DEFAULT_CONFIG, **(config or {})}
        self.bar_timeframe_minutes = bar_timeframe_minutes

        # Persistent analyzers - reused across scans
        self.structure_analyzer = MarketStructureAnalyzer(self.config)
        self._init_session_bar_analyzer()

        self._session_date: Optional[date] = None

        # Prior day data
        self.yesterday_high: Optional[float] = None
        self.yesterday_low: Optional[float] = None
        self.yesterday_close: Optional[float] = None
        self.yesterday_poc: Optional[float] = None
        self.yesterday_vah: Optional[float] = None
        self.yesterday_val: Optional[float] = None

    def _init_session_bar_analyzer(self):
        """Initialize session bar analyzer based on timeframe."""
        if self.bar_timeframe_minutes == 5:
            self.session_bar_analyzer = SessionAwareBarAnalyzer(
                bar_config=BAR_CONFIG_5MIN,
                session_config=SESSION_CONFIG_5MIN
            )
        else:
            self.session_bar_analyzer = SessionAwareBarAnalyzer(
                session_config=SessionConfig.orb_15min()
            )

    def set_prior_day(self, high: float, low: float, close: float,
                      poc: float = None, vah: float = None, val: float = None):
        """Set yesterday's levels - call once per day."""
        self.yesterday_high = high
        self.yesterday_low = low
        self.yesterday_close = close
        self.yesterday_poc = poc
        self.yesterday_vah = vah
        self.yesterday_val = val
        # Also set on structure analyzer
        self.structure_analyzer.set_prior_day(high, low, close, poc, vah, val)

    def reset_session(self):
        """Reset for new trading day."""
        self._init_session_bar_analyzer()
        self._session_date = None

    def _check_new_day(self, candles: List) -> bool:
        """Auto-reset if new trading day detected."""
        if not candles:
            return False

        candle_date = candles[-1].timestamp.date()

        if self._session_date is None:
            self._session_date = candle_date
            return False

        if candle_date != self._session_date:
            self.reset_session()
            self._session_date = candle_date
            return True

        return False

    def analyze(self, candles: List, ema39: float, atr: float,
                daily_atr: float = None, daily_ema20: float = None, cd_momentum : str = None ) -> Dict:
        """
        Complete integrated analysis - ALL logic here, no delegation.

        Session state persists across calls within same day.
        """
        self._check_new_day(candles)

        if not candles:
            return self._empty_result("No candles")

        num_bars = len(candles)
        reasoning_chain = [f"=== INTEGRATED ANALYSIS ({num_bars} bars) ==="]
        current_candle = candles[-1]
        current_price = current_candle.close

        # ===== 1. MARKET STRUCTURE (uses persistent self.structure_analyzer) =====
        structure = self.structure_analyzer.analyze(candles, ema39, atr, daily_atr)

        if not structure.zone_analysis:
            return self._empty_result("Could not analyze structure")

        current_atr = structure.zone_analysis.atr
        reasoning_chain.append(
            f"Structure: Longs {'YES' if structure.can_trade_long else 'NO'} | "
            f"Shorts {'YES' if structure.can_trade_short else 'NO'}"
        )

        # ===== 2. SESSION-AWARE BAR ANALYSIS (uses persistent self.session_bar_analyzer) =====
        support_levels = [b.price for b in structure.barrier_analysis.barriers if not b.is_resistance]
        resistance_levels = [b.price for b in structure.barrier_analysis.barriers if b.is_resistance]

        session_result = self.session_bar_analyzer.analyze(
            candles=candles,
            ema=ema39,
            session_date=candles[-1].timestamp.date(),
            bar_timeframe_minutes=self.bar_timeframe_minutes,
            support_levels=support_levels,
            resistance_levels=resistance_levels,
            prior_day_close=self.yesterday_close,
            daily_atr=daily_atr,
            ema39_upper=structure.upper_band,
            ema39_lower=structure.lower_band,
            prior_high=self.yesterday_high,
            prior_low=self.yesterday_low
        )

        bar_result = session_result.bar_analysis

        # ===== 3. GET SESSION CONTEXT - NOW WE USE IT! =====
        session_ctx = self.session_bar_analyzer.get_session_context()

        reasoning_chain.append(
            f"Session: Phase={session_result.session_phase.value} | Style={session_result.recommended_style.value}"
        )
        reasoning_chain.append(
            f"Bar: {bar_result.bar_type.value} | Trend: {bar_result.trend.value}"
        )
        reasoning_chain.append(
            f"Setup: {bar_result.setup.value} (Q:{bar_result.setup_quality:.0f} -- adj Q:{session_result.adjusted_quality:.0f}) | "
            f"Signal: {session_result.adjusted_signal.value}"
        )

        if session_result.signal_modified:
            reasoning_chain.append(f"Signal Modified: {session_result.modification_reason}")

        if bar_result.impulse_analysis and bar_result.impulse_analysis.is_impulse:
            imp = bar_result.impulse_analysis
            reasoning_chain.append(
                f"Impulse: {'STRONG' if imp.is_strong_impulse else ''} {imp.direction} (RvA:{imp.range_vs_atr:.1f})"
            )

        if bar_result.volume_analysis:
            reasoning_chain.append(f"Volume: {bar_result.volume_analysis.confirmation.value}")

        if bar_result.location_analysis:
            loc = bar_result.location_analysis
            if loc.at_resistance or loc.at_support or loc.broke_resistance or loc.broke_support:
                loc_parts = []
                if loc.at_support: loc_parts.append("at SUP")
                if loc.at_resistance: loc_parts.append("at RES")
                if loc.broke_support: loc_parts.append("BROKE_SUP")
                if loc.broke_resistance: loc_parts.append("BROKE_RES")
                reasoning_chain.append(f"Location: {' | '.join(loc_parts)}")

        if bar_result.two_bar_pattern and bar_result.two_bar_pattern.pattern != TwoBarPattern.NONE:
            reasoning_chain.append(
                f"Two-Bar: {bar_result.two_bar_pattern.pattern.value} ({bar_result.two_bar_pattern.direction})"
            )

        # 3. SESSION PERMISSION CHECK
        session_permits = True
        session_block_reason = None

        if session_result.session_phase == SessionPhase.INITIAL_BALANCE:
            session_permits = False
            session_block_reason = "Initial Balance - NO TRADE"
            reasoning_chain.append("Session: IB forming, no trades")
        elif session_result.adjusted_signal == EntrySignal.NO_TRADE and session_result.signal_modified:
            session_permits = False
            session_block_reason = session_result.modification_reason
            reasoning_chain.append(f"Session blocked: {session_block_reason}")

        # NEW: Range exhaustion block for 15-min bars
        if (self.bar_timeframe_minutes == 15
                and num_bars > 20
                and session_result.range_spent_pct > 80):
            session_permits = False
            session_block_reason = f"Range exhausted ({session_result.range_spent_pct:.0f}% spent, {num_bars} bars)"
            reasoning_chain.append(f"Session blocked: Late session range exhaustion")

        # 4. VAH/VAL BREAK TRACKING (Early Session)
        current_close = candles[-1].close
        vah_broken = False
        val_broken = False
        early_session_tradable = True
        is_early = session_result.session_phase in [SessionPhase.INITIAL_BALANCE, SessionPhase.EARLY_SESSION]

        if is_early and self.config.get('require_vah_val_early', True):
            vah_break_pct = self.config.get('vah_break_atr_pct', 0.10)
            val_break_pct = self.config.get('val_break_atr_pct', 0.10)

            if self.yesterday_vah:
                vah_threshold = self.yesterday_vah + current_atr * vah_break_pct
                vah_broken = current_close > vah_threshold
                reasoning_chain.append(
                    f"VAH: {self.yesterday_vah:.2f} | Threshold: {vah_threshold:.2f} | "
                    f"{'BROKEN' if vah_broken else 'not broken'}"
                )

            if self.yesterday_val:
                val_threshold = self.yesterday_val - current_atr * val_break_pct
                val_broken = current_close < val_threshold
                reasoning_chain.append(
                    f"VAL: {self.yesterday_val:.2f} | Threshold: {val_threshold:.2f} | "
                    f"{'BROKEN' if val_broken else 'not broken'}"
                )

            early_session_tradable = vah_broken or val_broken
            if not early_session_tradable:
                reasoning_chain.append("Early session NOT tradable (no VAH/VAL break)")

        # 5. COMBINE PERMISSIONS
        structure_allows_long = structure.can_trade_long
        structure_allows_short = structure.can_trade_short

        if is_early and self.config.get('require_vah_val_early', True):
            if not vah_broken:
                structure_allows_long = False
                if structure.can_trade_long:
                    reasoning_chain.append("Early session: Longs blocked (VAH not broken)")
            if not val_broken:
                structure_allows_short = False
                if structure.can_trade_short:
                    reasoning_chain.append("Early session: Shorts blocked (VAL not broken)")

        # 6. RED BAR RULE WITH EXCEPTIONS
        current_candle = candles[-1]
        is_red_bar = current_candle.close < current_candle.open
        red_bar_blocks_long = False
        red_bar_exception = None

        if is_red_bar and structure_allows_long:
            if bar_result.bar_type == BarType.INSIDE_BAR:
                red_bar_exception = "inside_bar"
            elif bar_result.bar_type == BarType.HAMMER:
                red_bar_exception = "hammer"
            elif bar_result.bar_type == BarType.ENGULFING_BULL:
                red_bar_exception = "engulfing_bull"
            elif bar_result.trend == TrendState.PULLBACK_IN_UP:
                red_bar_exception = "pullback_in_uptrend"
            elif len(candles) > 1:
                candle_range = current_candle.high - current_candle.low
                if candle_range > 0:
                    lower_wick = min(current_candle.open, current_candle.close) - current_candle.low
                    if lower_wick / candle_range > self.config.get('rejection_wick_pct', 0.50):
                        red_bar_exception = "rejection_wick"

            if red_bar_exception:
                reasoning_chain.append(f"Red bar exception: {red_bar_exception}")
            else:
                red_bar_blocks_long = True
                structure_allows_long = False
                reasoning_chain.append("Red bar blocks longs (no exception)")

        # 6B. EMA20 HARD BLOCK RULES
        current_close = candles[-1].close
        ema20_blocks_long = False
        ema20_block_reasons = []

        # Rule 1: Daily EMA20 hard block
        # if daily_ema20 is not None and current_close < daily_ema20:
        #     ema20_blocks_long = True
        #     ema20_block_reasons.append(f"daily_ema20={daily_ema20:.2f}")
        #     structure_allows_long = False
        #     reasoning_chain.append(f"EMA20 HARD BLOCK: Price {current_close:.2f} < Daily EMA20 {daily_ema20:.2f}")

        # Rule 2: 5-min candle EMA20 hard block (candle.ema20 attribute)
        candle_ema20 = getattr(candles[-1], 'ema20', None)
        # if candle_ema20 is not None and current_close < candle_ema20 and current_close < ema39 and self.bar_timeframe_minutes == 5:
        #     ema20_blocks_long = True
        #     ema20_block_reasons.append(f"candle_ema20={candle_ema20:.2f}")
        #     structure_allows_long = False
        #     reasoning_chain.append(f"EMA20 HARD BLOCK: Price {current_close:.2f} < 5min EMA20 {candle_ema20:.2f}")

        # 7. DETERMINE FINAL SIGNAL
        execute_now = False
        direction = "none"
        entry_timing = "none"
        blocked_by = None
        adjusted_signal = session_result.adjusted_signal

        bar_direction = None
        if adjusted_signal in [EntrySignal.ENTER_LONG, EntrySignal.WAIT_LONG]:
            bar_direction = "long"
        elif adjusted_signal in [EntrySignal.ENTER_SHORT, EntrySignal.WAIT_SHORT]:
            bar_direction = "short"

        if not session_permits:
            direction = "none"
            blocked_by = session_block_reason
            reasoning_chain.append(f"SESSION BLOCKS: {blocked_by}")
        elif bar_direction == "long":
            if structure_allows_long:
                direction = "long"
                if adjusted_signal == EntrySignal.ENTER_LONG:
                    execute_now = True
                    entry_timing = "now"
                    reasoning_chain.append("LONG: Structure + Session allow, Signal = ENTER")
                else:
                    entry_timing = "wait_trigger"
                    reasoning_chain.append("LONG: Structure + Session allow, Signal = WAIT")
            else:
                direction = "none"
                if red_bar_blocks_long:
                    blocked_by = "Red bar blocks longs"
                elif ema20_blocks_long:
                    blocked_by = f"EMA20 hard block ({', '.join(ema20_block_reasons)})"
                elif not early_session_tradable:
                    blocked_by = "VAH not broken - early session"
                else:
                    blocked_by = structure.structural_bias.reason_no_longs or "Structure blocks longs"
                reasoning_chain.append(f"LONG blocked: {blocked_by}")
        elif bar_direction == "short":
            if structure_allows_short:
                direction = "short"
                if adjusted_signal == EntrySignal.ENTER_SHORT:
                    execute_now = True
                    entry_timing = "now"
                    reasoning_chain.append("SHORT: Structure + Session allow, Signal = ENTER")
                else:
                    entry_timing = "wait_trigger"
                    reasoning_chain.append("SHORT: Structure + Session allow, Signal = WAIT")
            else:
                direction = "none"
                if not early_session_tradable:
                    blocked_by = "VAL not broken - early session"
                else:
                    blocked_by = structure.structural_bias.reason_no_shorts or "Structure blocks shorts"
                reasoning_chain.append(f"SHORT blocked: {blocked_by}")
        else:
            if structure_allows_long and not structure_allows_short:
                direction = "long"
                entry_timing = "wait_setup"
                reasoning_chain.append("WATCH LONG: Structure allows, waiting for setup")
            elif structure_allows_short and not structure_allows_long:
                direction = "short"
                entry_timing = "wait_setup"
                reasoning_chain.append("WATCH SHORT: Structure allows, waiting for setup")
            elif structure_allows_long and structure_allows_short:
                direction = structure.preferred_direction
                entry_timing = "wait_setup"
                reasoning_chain.append(f"WATCH {direction.upper()}: Either allowed")
            else:
                direction = "none"
                if not early_session_tradable:
                    blocked_by = "VAH/VAL not broken - early session"
                else:
                    blocked_by = "Structure blocks all directions"
                reasoning_chain.append(f"NO TRADE: {blocked_by}")

        # 8. CALCULATE STOPS/TARGETS
        current_price = current_candle.close

        # Extract parameters for dynamic target selection
        volume_conf = bar_result.volume_analysis.confirmation.value if bar_result.volume_analysis else None
        setup_type_str = bar_result.setup.value if bar_result.setup else None
        impulse_rva = bar_result.impulse_analysis.range_vs_atr if (bar_result.impulse_analysis and bar_result.impulse_analysis.is_impulse) else None
        ib_bias_val = None
        if session_ctx:
            ib_bias_val = session_ctx.directional_bias
        stop_target = calculate_stop_target(
            direction=direction if direction in ["long", "short"] else "none",
            current_price=current_price,
            barriers=structure.barrier_analysis.barriers,
            atr=current_atr,
            config=self.config,
            session_style=session_result.recommended_style.value if session_result.recommended_style else None,
            volume_confirmation=volume_conf,
            ib_bias=ib_bias_val,
            setup_type=setup_type_str,
            impulse_strength=impulse_rva,
            cd_momentum=cd_momentum,
            range_expansion =session_ctx.range_expansion,
            range_spent_pct=session_ctx.range_spent_pct,
            normalized_ib_range=session_ctx.normalized_ib_range,
            projected_day_high_min=session_ctx.projected_day_high_min,
            projected_day_high_max=session_ctx.projected_day_high_max,
            projected_day_low_min=session_ctx.projected_day_low_min,
            projected_day_low_max=session_ctx.projected_day_low_max

        )

        if self.bar_timeframe_minutes == 5:
            stop_price = bar_result.stop_price or stop_target["stop_price"]
        else:
            stop_price = stop_target["stop_price"] or bar_result.stop_price

        if session_result.recommended_style.value == "aggressive_breakout" :
            if direction == "long":
                stop_price = stop_price - (0.5 * current_atr)
            elif direction == "short":
                stop_price = stop_price + (0.5 * current_atr)


        target_price = stop_target["target_price"]
        risk_reward = stop_target["risk_reward"]
        if risk_reward is None:
            risk_reward = 0.0
            if stop_price and target_price:
                if direction == "long":
                    risk = current_price - stop_price
                    reward = target_price - current_price
                else:
                    risk = stop_price - current_price
                    reward = current_price - target_price
                if risk > 0:
                    risk_reward = round(reward / risk, 2)

        if stop_price and target_price:
            # Log target escalation if it happened
            if stop_target.get("target_escalated"):
                reasoning_chain.append(f"Target ESCALATED: {stop_target['original_target']:.2f} -> {target_price:.2f} ({stop_target['escalation_reason']})")
            reasoning_chain.append(f"Stop: {stop_price:.2f} | Target: {target_price:.2f}")
            reasoning_chain.append(f"Stop barrier: {stop_target['stop_barrier']} | Target Barrier: {stop_target['target_barrier']}")
            reasoning_chain.append(f"trigger_price : {bar_result.trigger_price} | risk_reward: {risk_reward}")

        # 9. BUILD TRADE DECISION
        structure_permits = (direction == "long" and structure_allows_long) or \
                            (direction == "short" and structure_allows_short) or \
                            (direction in ["either", "long", "short"] and entry_timing == "wait_setup")

        action = _build_action_string(execute_now, direction, entry_timing, bar_result, blocked_by, session_result)

        rules_applied = []
        if red_bar_blocks_long:
            rules_applied.append("RED_BAR_BLOCKS_LONG")
        if red_bar_exception:
            rules_applied.append(f"RED_BAR_EXCEPTION:{red_bar_exception}")
        if ema20_blocks_long:
            rules_applied.append(f"EMA20_BLOCKS_LONG:{','.join(ema20_block_reasons)}")
        if not early_session_tradable:
            rules_applied.append("EARLY_SESSION_VAH_VAL_REQUIRED")
        if not session_permits:
            rules_applied.append(f"SESSION_BLOCK:{session_result.session_phase.value}")
        if session_result.signal_modified:
            rules_applied.append(f"SIGNAL_MODIFIED:{session_result.modification_reason}")

        trade_decision = TradeDecision(
            structure_permits=structure_permits,
            session_permits=session_permits,
            session_phase=session_result.session_phase.value,
            session_block_reason=session_block_reason,
            direction=direction,
            entry_timing=entry_timing,
            action=action,
            structure_decision=f"Longs: {'✓' if structure.can_trade_long else '✗'} | Shorts: {'✓' if structure.can_trade_short else '✗'}",
            session_decision=f"Phase: {session_result.session_phase.value} | Style: {session_result.recommended_style.value}",
            bar_decision=f"Setup: {bar_result.setup.value} | Signal: {session_result.adjusted_signal.value}",
            trigger_price=bar_result.trigger_price,
            rules_applied=rules_applied,
            blocked_by=blocked_by,
            exception_applied=red_bar_exception,
            reasoning_chain=reasoning_chain,
            stop_price=stop_price,
            target_price=target_price,
            stop_barrier=stop_target["stop_barrier"],
            target_barrier=stop_target["target_barrier"],
            risk_reward=risk_reward,
            setup=bar_result.setup,
            setup_quality=bar_result.setup_quality,
            adjusted_quality=session_result.adjusted_quality,
            trend=bar_result.trend,
            bar_type=bar_result.bar_type,
            is_extended=bar_result.is_extended,
            at_support=bar_result.at_support,
            at_resistance=bar_result.at_resistance,
            ib_high=session_result.ib_high,
            ib_low=session_result.ib_low,
            ib_complete=session_result.ib_complete,
            ib_extension=session_result.current_ib_extension,
            range_spent_pct=session_result.range_spent_pct,
            normalized_ib_range=session_ctx.normalized_ib_range,
            impulse_analysis=bar_result.impulse_analysis,
            volume_analysis=bar_result.volume_analysis,
            location_analysis=bar_result.location_analysis,
            two_bar_pattern=bar_result.two_bar_pattern,
            phase_style=session_result.recommended_style,
            position_size_mult=session_result.position_size_mult
        )

        # 10. BUILD COMPREHENSIVE RESULT DICT
        return {
            "bars_analyzed": num_bars,
            "early_session": is_early,
            "structure": structure,
            "ema39": structure.ema39,
            "ema39_slope": structure.zone_analysis.ema39_slope,
            "ema39_slope_bias": structure.zone_analysis.ema39_slope_bias,
            "upper_band": structure.upper_band,
            "lower_band": structure.lower_band,
            "zone": structure.zone_analysis.zone.value,
            "zone_description": structure.zone_analysis.zone_description,
            "zone_favors": structure.zone_analysis.zone_favors,
            "structure_allows_long": structure.can_trade_long,
            "structure_allows_short": structure.can_trade_short,
            "can_trade_long": structure_allows_long,
            "can_trade_short": structure_allows_short,
            "preferred_direction": structure.preferred_direction,
            "structure_narrative": structure.structure_narrative,
            "structure_guidance": structure.action_guidance,
            "session_phase": session_result.session_phase.value,
            "session_style": session_result.recommended_style.value,
            "session_permits": session_permits,
            "session_block_reason": session_block_reason,
            "ib_high": session_result.ib_high,
            "ib_low": session_result.ib_low,
            "ib_complete": session_result.ib_complete,
            "ib_extension": session_result.current_ib_extension,
            "range_spent_pct": session_result.range_spent_pct,
            "position_size_mult": session_result.position_size_mult,
            "signal_modified": session_result.signal_modified,
            "modification_reason": session_result.modification_reason,
            "vah_broken": vah_broken,
            "val_broken": val_broken,
            "early_session_tradable": early_session_tradable,
            "gap_type": structure.open_analysis.gap_type.value if structure.open_analysis else "none",
            "gap_size": structure.open_analysis.gap_size if structure.open_analysis else 0,
            "gap_size_atr": structure.open_analysis.gap_size_atr if structure.open_analysis else 0,
            "open_vs_ema": structure.open_analysis.open_vs_ema39 if structure.open_analysis else "unknown",
            "open_bias": structure.open_analysis.open_bias if structure.open_analysis else "neutral",
            "bar_type": bar_result.bar_type.value,
            "trend": bar_result.trend.value,
            "setup": bar_result.setup.value,
            "setup_quality": bar_result.setup_quality,
            "adjusted_quality": session_result.adjusted_quality,
            "bar_signal": bar_result.signal.value,
            "adjusted_signal": session_result.adjusted_signal.value,
            "bar_entry_now": bar_result.entry_now,
            "is_extended": bar_result.is_extended,
            "at_support": bar_result.at_support,
            "at_resistance": bar_result.at_resistance,
            "at_vwap": bar_result.at_vwap,
            "consecutive_bull": bar_result.consecutive_bull,
            "consecutive_bear": bar_result.consecutive_bear,
            "signal_reason": bar_result.signal_reason,
            "impulse_analysis": bar_result.impulse_analysis,
            "volume_analysis": bar_result.volume_analysis,
            "location_analysis": bar_result.location_analysis,
            "two_bar_pattern": bar_result.two_bar_pattern,
            "consolidation": bar_result.consolidation,
            "consolidation_state": bar_result.consolidation.state.value if bar_result.consolidation else "none",
            "trade_decision": trade_decision,
            "execute_now": trade_decision.execute_now,
            "direction": trade_decision.direction,
            "entry_timing": trade_decision.entry_timing,
            "action": trade_decision.action,
            "trigger_price": trade_decision.trigger_price,
            "stop_price": trade_decision.stop_price,
            "target_price": trade_decision.target_price,
            "long_targets": stop_target.get("long_targets", []),
            "short_targets": stop_target.get("short_targets", []),
            "risk_reward": trade_decision.risk_reward,
            "blocked_by": trade_decision.blocked_by,
            "red_bar_blocks_long": red_bar_blocks_long,
            "red_bar_exception": red_bar_exception,
            "ema20_blocks_long": ema20_blocks_long,
            "daily_ema20": daily_ema20,
            "candle_ema20": candle_ema20,
            "rules_applied": rules_applied,
            "reasoning_chain": reasoning_chain,
            "barriers": [str(b) for b in structure.barrier_analysis.barriers[:15]],
            "active_resistance": [str(b) for b in structure.barrier_analysis.active_resistance],
            "active_support": [str(b) for b in structure.barrier_analysis.active_support],
            "nearest_resistance": str(
                structure.barrier_analysis.nearest_resistance) if structure.barrier_analysis.nearest_resistance else None,
            "nearest_support": str(
                structure.barrier_analysis.nearest_support) if structure.barrier_analysis.nearest_support else None,
            # "session_result": session_result,
        }

    def _empty_result(self, reason: str) -> Dict:
        """Return empty result."""
        return {
            "bars_analyzed": 0,
            "reason": reason,
            "execute_now": False,
            "direction": "none",
            "blocked_by": reason,
        }


# =============================================================================
# MAIN INTEGRATED ANALYSIS FUNCTION
# =============================================================================

def analyze_integrated(
        candles: List,
        ema39: float ,
        atr: float ,
        bar_timeframe_minutes: int,
        yesterday_high: float = None,
        yesterday_low: float = None,
        yesterday_close: float = None,
        yesterday_poc: float = None,
        yesterday_vah: float = None,
        yesterday_val: float = None,
        daily_atr: float = None,
        daily_ema20: float = None,           # NEW: Daily bar EMA20 for hard block
        session_bar_analyzer: SessionAwareBarAnalyzer = None,
        config: Dict = None
) -> Dict:
    """
    Complete integrated analysis combining:
    1. Market Structure (zones, barriers, bias)
    2. Session-Aware Bar Analysis (phase, impulse, volume, location, two-bar)

    Returns comprehensive dict with TradeDecision.
    """
    config = {**DEFAULT_CONFIG, **(config or {})}

    if not candles:
        return _empty_result("No candles")

    num_bars = len(candles)
    reasoning_chain = [f"=== INTEGRATED ANALYSIS ({num_bars} bars) ==="]

    # 1. MARKET STRUCTURE ANALYSIS
    structure_analyzer = MarketStructureAnalyzer(config)
    if yesterday_high:
        structure_analyzer.set_prior_day(
            high=yesterday_high, low=yesterday_low, close=yesterday_close,
            poc=yesterday_poc, vah=yesterday_vah, val=yesterday_val
        )

    structure = structure_analyzer.analyze(candles, ema39, atr, daily_atr)

    if not structure.zone_analysis:
        return _empty_result("Could not analyze structure")

    current_atr = structure.zone_analysis.atr
    reasoning_chain.append(
        f"Structure: Longs {'YES' if structure.can_trade_long else 'NO'} | "
        f"Shorts {'YES' if structure.can_trade_short else 'NO'}"
    )
    reasoning_chain.append(
        f"Zone: {structure.zone_analysis.zone.value} | EMA Slope: {structure.zone_analysis.ema39_slope_bias}"
    )

    # 2. SESSION-AWARE BAR ANALYSIS
    if session_bar_analyzer is None:
        if bar_timeframe_minutes == 5:
            session_bar_analyzer = SessionAwareBarAnalyzer( bar_config=BAR_CONFIG_5MIN, session_config=SESSION_CONFIG_5MIN)
        elif bar_timeframe_minutes == 15:
            session_bar_analyzer = SessionAwareBarAnalyzer( session_config= SessionConfig.orb_15min())

    support_levels = [b.price for b in structure.barrier_analysis.barriers if not b.is_resistance]
    resistance_levels = [b.price for b in structure.barrier_analysis.barriers if b.is_resistance]

    session_result = session_bar_analyzer.analyze(
        candles=candles, ema=ema39,  session_date= candles[-1].timestamp.date(), bar_timeframe_minutes=bar_timeframe_minutes,
        support_levels=support_levels, resistance_levels=resistance_levels,
        prior_day_close=yesterday_close, daily_atr=daily_atr, ema39_upper = structure.upper_band, ema39_lower = structure.lower_band,
        prior_high=yesterday_high, prior_low=yesterday_low )


    bar_result = session_result.bar_analysis
    session_ctx = session_bar_analyzer.get_session_context()

    reasoning_chain.append(
        f"Session: Phase={session_result.session_phase.value} | Style={session_result.recommended_style.value}"
    )
    reasoning_chain.append(
        f"Bar: {bar_result.bar_type.value} | Trend: {bar_result.trend.value}"
    )
    reasoning_chain.append(
        f"Setup: {bar_result.setup.value} (Q:{bar_result.setup_quality:.0f} -- adj Q:{session_result.adjusted_quality:.0f}) | "
        f"Signal: {session_result.adjusted_signal.value}"
    )

    if session_result.signal_modified:
        reasoning_chain.append(f"Signal Modified: {session_result.modification_reason}")

    if bar_result.impulse_analysis and bar_result.impulse_analysis.is_impulse:
        imp = bar_result.impulse_analysis
        reasoning_chain.append(
            f"Impulse: {'STRONG' if imp.is_strong_impulse else ''} {imp.direction} (RvA:{imp.range_vs_atr:.1f})"
        )

    if bar_result.volume_analysis:
        reasoning_chain.append(f"Volume: {bar_result.volume_analysis.confirmation.value}")

    if bar_result.location_analysis:
        loc = bar_result.location_analysis
        if loc.at_resistance or loc.at_support or loc.broke_resistance or loc.broke_support:
            loc_parts = []
            if loc.at_support: loc_parts.append("at SUP")
            if loc.at_resistance: loc_parts.append("at RES")
            if loc.broke_support: loc_parts.append("BROKE_SUP")
            if loc.broke_resistance: loc_parts.append("BROKE_RES")
            reasoning_chain.append(f"Location: {' | '.join(loc_parts)}")

    if bar_result.two_bar_pattern and bar_result.two_bar_pattern.pattern != TwoBarPattern.NONE:
        reasoning_chain.append(
            f"Two-Bar: {bar_result.two_bar_pattern.pattern.value} ({bar_result.two_bar_pattern.direction})"
        )

    # 3. SESSION PERMISSION CHECK
    session_permits = True
    session_block_reason = None

    if session_result.session_phase == SessionPhase.INITIAL_BALANCE:
        session_permits = False
        session_block_reason = "Initial Balance - NO TRADE"
        reasoning_chain.append("Session: IB forming, no trades")
    elif session_result.adjusted_signal == EntrySignal.NO_TRADE and session_result.signal_modified:
        session_permits = False
        session_block_reason = session_result.modification_reason
        reasoning_chain.append(f"Session blocked: {session_block_reason}")

    # NEW: Range exhaustion block for 15-min bars
    if (bar_timeframe_minutes == 15
            and num_bars > 20
            and session_result.range_spent_pct > 80):
        session_permits = False
        session_block_reason = f"Range exhausted ({session_result.range_spent_pct:.0f}% spent, {num_bars} bars)"
        reasoning_chain.append(f"Session blocked: Late session range exhaustion")

    # 4. VAH/VAL BREAK TRACKING (Early Session)
    current_close = candles[-1].close
    vah_broken = False
    val_broken = False
    early_session_tradable = True
    is_early = session_result.session_phase in [SessionPhase.INITIAL_BALANCE, SessionPhase.EARLY_SESSION]

    if is_early and config.get('require_vah_val_early', True):
        vah_break_pct = config.get('vah_break_atr_pct', 0.10)
        val_break_pct = config.get('val_break_atr_pct', 0.10)

        if yesterday_vah:
            vah_threshold = yesterday_vah + current_atr * vah_break_pct
            vah_broken = current_close > vah_threshold
            reasoning_chain.append(
                f"VAH: {yesterday_vah:.2f} | Threshold: {vah_threshold:.2f} | "
                f"{'BROKEN' if vah_broken else 'not broken'}"
            )

        if yesterday_val:
            val_threshold = yesterday_val - current_atr * val_break_pct
            val_broken = current_close < val_threshold
            reasoning_chain.append(
                f"VAL: {yesterday_val:.2f} | Threshold: {val_threshold:.2f} | "
                f"{'BROKEN' if val_broken else 'not broken'}"
            )

        early_session_tradable = vah_broken or val_broken
        if not early_session_tradable:
            reasoning_chain.append("Early session NOT tradable (no VAH/VAL break)")

    # 5. COMBINE PERMISSIONS
    structure_allows_long = structure.can_trade_long
    structure_allows_short = structure.can_trade_short

    if is_early and config.get('require_vah_val_early', True):
        if not vah_broken:
            structure_allows_long = False
            if structure.can_trade_long:
                reasoning_chain.append("Early session: Longs blocked (VAH not broken)")
        if not val_broken:
            structure_allows_short = False
            if structure.can_trade_short:
                reasoning_chain.append("Early session: Shorts blocked (VAL not broken)")

    # 6. RED BAR RULE WITH EXCEPTIONS
    current_candle = candles[-1]
    is_red_bar = current_candle.close < current_candle.open
    red_bar_blocks_long = False
    red_bar_exception = None

    if is_red_bar and structure_allows_long:
        if bar_result.bar_type == BarType.INSIDE_BAR:
            red_bar_exception = "inside_bar"
        elif bar_result.bar_type == BarType.HAMMER:
            red_bar_exception = "hammer"
        elif bar_result.bar_type == BarType.ENGULFING_BULL:
            red_bar_exception = "engulfing_bull"
        elif bar_result.trend == TrendState.PULLBACK_IN_UP:
            red_bar_exception = "pullback_in_uptrend"
        elif len(candles) > 1:
            candle_range = current_candle.high - current_candle.low
            if candle_range > 0:
                lower_wick = min(current_candle.open, current_candle.close) - current_candle.low
                if lower_wick / candle_range > config.get('rejection_wick_pct', 0.50):
                    red_bar_exception = "rejection_wick"

        if red_bar_exception:
            reasoning_chain.append(f"Red bar exception: {red_bar_exception}")
        else:
            red_bar_blocks_long = True
            structure_allows_long = False
            reasoning_chain.append("Red bar blocks longs (no exception)")

    # 6B. EMA20 HARD BLOCK RULES
    current_close = candles[-1].close
    ema20_blocks_long = False
    ema20_block_reasons = []

    # Rule 1: Daily EMA20 hard block
    # if daily_ema20 is not None and current_close < daily_ema20:
    #     ema20_blocks_long = True
    #     ema20_block_reasons.append(f"daily_ema20={daily_ema20:.2f}")
    #     structure_allows_long = False
    #     reasoning_chain.append(f"EMA20 HARD BLOCK: Price {current_close:.2f} < Daily EMA20 {daily_ema20:.2f}")

    # Rule 2: 5-min candle EMA20 hard block (candle.ema20 attribute)
    candle_ema20 = getattr(candles[-1], 'ema20', None)
    if candle_ema20 is not None and current_close < candle_ema20 and current_close < ema39 and bar_timeframe_minutes == 5:
        ema20_blocks_long = True
        ema20_block_reasons.append(f"candle_ema20={candle_ema20:.2f}")
        structure_allows_long = False
        reasoning_chain.append(f"EMA20 HARD BLOCK: Price {current_close:.2f} < 5min EMA20 {candle_ema20:.2f}")

    # 7. DETERMINE FINAL SIGNAL
    execute_now = False
    direction = "none"
    entry_timing = "none"
    blocked_by = None
    adjusted_signal = session_result.adjusted_signal

    bar_direction = None
    if adjusted_signal in [EntrySignal.ENTER_LONG, EntrySignal.WAIT_LONG]:
        bar_direction = "long"
    elif adjusted_signal in [EntrySignal.ENTER_SHORT, EntrySignal.WAIT_SHORT]:
        bar_direction = "short"

    if not session_permits:
        direction = "none"
        blocked_by = session_block_reason
        reasoning_chain.append(f"SESSION BLOCKS: {blocked_by}")
    elif bar_direction == "long":
        if structure_allows_long:
            direction = "long"
            if adjusted_signal == EntrySignal.ENTER_LONG:
                execute_now = True
                entry_timing = "now"
                reasoning_chain.append("LONG: Structure + Session allow, Signal = ENTER")
            else:
                entry_timing = "wait_trigger"
                reasoning_chain.append("LONG: Structure + Session allow, Signal = WAIT")
        else:
            direction = "none"
            if red_bar_blocks_long:
                blocked_by = "Red bar blocks longs"
            elif ema20_blocks_long:
                blocked_by = f"EMA20 hard block ({', '.join(ema20_block_reasons)})"
            elif not early_session_tradable:
                blocked_by = "VAH not broken - early session"
            else:
                blocked_by = structure.structural_bias.reason_no_longs or "Structure blocks longs"
            reasoning_chain.append(f"LONG blocked: {blocked_by}")
    elif bar_direction == "short":
        if structure_allows_short:
            direction = "short"
            if adjusted_signal == EntrySignal.ENTER_SHORT:
                execute_now = True
                entry_timing = "now"
                reasoning_chain.append("SHORT: Structure + Session allow, Signal = ENTER")
            else:
                entry_timing = "wait_trigger"
                reasoning_chain.append("SHORT: Structure + Session allow, Signal = WAIT")
        else:
            direction = "none"
            if not early_session_tradable:
                blocked_by = "VAL not broken - early session"
            else:
                blocked_by = structure.structural_bias.reason_no_shorts or "Structure blocks shorts"
            reasoning_chain.append(f"SHORT blocked: {blocked_by}")
    else:
        if structure_allows_long and not structure_allows_short:
            direction = "long"
            entry_timing = "wait_setup"
            reasoning_chain.append("WATCH LONG: Structure allows, waiting for setup")
        elif structure_allows_short and not structure_allows_long:
            direction = "short"
            entry_timing = "wait_setup"
            reasoning_chain.append("WATCH SHORT: Structure allows, waiting for setup")
        elif structure_allows_long and structure_allows_short:
            direction = structure.preferred_direction
            entry_timing = "wait_setup"
            reasoning_chain.append(f"WATCH {direction.upper()}: Either allowed")
        else:
            direction = "none"
            if not early_session_tradable:
                blocked_by = "VAH/VAL not broken - early session"
            else:
                blocked_by = "Structure blocks all directions"
            reasoning_chain.append(f"NO TRADE: {blocked_by}")

    # 8. CALCULATE STOPS/TARGETS (Session-Aware)
    current_price = current_candle.close

    # Get volume confirmation state
    volume_confirmation_val = None
    if bar_result.volume_analysis:
        volume_confirmation_val = bar_result.volume_analysis.confirmation.value

    # Get IB bias from session context
    ib_bias_val = None
    if session_ctx:
        ib_bias_val = session_ctx.directional_bias

    stop_target = calculate_stop_target(
        direction=direction if direction in ["long", "short"] else "none",
        current_price=current_price,
        barriers=structure.barrier_analysis.barriers,
        atr=current_atr,
        config=config,
        # Session-aware parameters
        session_style=session_result.recommended_style.value,
        volume_confirmation=volume_confirmation_val,
        ib_bias=ib_bias_val,
    )

    # Log target escalation if it occurred
    if stop_target.get("target_escalated"):
        reasoning_chain.append(
            f"Target ESCALATED: {stop_target['original_target']:.2f} -> {stop_target['target_price']:.2f} "
            f"({stop_target['escalation_reason']})"
        )

    stop_price = bar_result.stop_price or stop_target["stop_price"]
    target_price = stop_target["target_price"]
    risk_reward = stop_target["risk_reward"]
    if risk_reward is None:
        risk_reward = 0.0
        if stop_price and target_price:
            if direction == "long":
                risk = current_price - stop_price
                reward = target_price - current_price
            else:
                risk = stop_price - current_price
                reward = current_price - target_price
            if risk > 0:
                risk_reward = round(reward / risk, 2)

    if stop_price and target_price:
        reasoning_chain.append(f"Stop: {stop_price:.2f} | Target: {target_price:.2f}")

    # 9. BUILD TRADE DECISION
    structure_permits = (direction == "long" and structure_allows_long) or \
                        (direction == "short" and structure_allows_short) or \
                        (direction in ["either", "long", "short"] and entry_timing == "wait_setup")

    action = _build_action_string(execute_now, direction, entry_timing, bar_result, blocked_by, session_result)

    rules_applied = []
    if red_bar_blocks_long:
        rules_applied.append("RED_BAR_BLOCKS_LONG")
    if red_bar_exception:
        rules_applied.append(f"RED_BAR_EXCEPTION:{red_bar_exception}")
    if ema20_blocks_long:
        rules_applied.append(f"EMA20_BLOCKS_LONG:{','.join(ema20_block_reasons)}")
    if not early_session_tradable:
        rules_applied.append("EARLY_SESSION_VAH_VAL_REQUIRED")
    if not session_permits:
        rules_applied.append(f"SESSION_BLOCK:{session_result.session_phase.value}")
    if session_result.signal_modified:
        rules_applied.append(f"SIGNAL_MODIFIED:{session_result.modification_reason}")

    trade_decision = TradeDecision(
        structure_permits=structure_permits,
        session_permits=session_permits,
        session_phase=session_result.session_phase.value,
        session_block_reason=session_block_reason,
        direction=direction,
        entry_timing=entry_timing,
        action=action,
        structure_decision=f"Longs: {'✓' if structure.can_trade_long else '✗'} | Shorts: {'✓' if structure.can_trade_short else '✗'}",
        session_decision=f"Phase: {session_result.session_phase.value} | Style: {session_result.recommended_style.value}",
        bar_decision=f"Setup: {bar_result.setup.value} | Signal: {session_result.adjusted_signal.value}",
        trigger_price=bar_result.trigger_price,
        rules_applied=rules_applied,
        blocked_by=blocked_by,
        exception_applied=red_bar_exception,
        reasoning_chain=reasoning_chain,
        stop_price=stop_price,
        target_price=target_price,
        stop_barrier=stop_target["stop_barrier"],
        target_barrier=stop_target["target_barrier"],
        risk_reward=risk_reward,
        setup=bar_result.setup,
        setup_quality=bar_result.setup_quality,
        adjusted_quality=session_result.adjusted_quality,
        normalized_ib_range=session_ctx.normalized_ib_range if session_ctx else None,
        trend=bar_result.trend,
        bar_type=bar_result.bar_type,
        is_extended=bar_result.is_extended,
        at_support=bar_result.at_support,
        at_resistance=bar_result.at_resistance,
        ib_high=session_result.ib_high,
        ib_low=session_result.ib_low,
        ib_complete=session_result.ib_complete,
        ib_extension=session_result.current_ib_extension,
        range_spent_pct=session_result.range_spent_pct,
        impulse_analysis=bar_result.impulse_analysis,
        volume_analysis=bar_result.volume_analysis,
        location_analysis=bar_result.location_analysis,
        two_bar_pattern=bar_result.two_bar_pattern,
        phase_style=session_result.recommended_style,
        position_size_mult=session_result.position_size_mult,
        target_escalated=stop_target.get("target_escalated", False),
        escalation_reason=stop_target.get("escalation_reason"),
        original_target=stop_target.get("original_target"),
        original_target_barrier=stop_target.get("original_target_barrier"),
    )

    # 10. BUILD COMPREHENSIVE RESULT DICT
    return {
        "bars_analyzed": num_bars,
        "early_session": is_early,
        "structure": structure,
        "ema39": structure.ema39,
        "ema39_slope": structure.zone_analysis.ema39_slope,
        "ema39_slope_bias": structure.zone_analysis.ema39_slope_bias,
        "upper_band": structure.upper_band,
        "lower_band": structure.lower_band,
        "zone": structure.zone_analysis.zone.value,
        "zone_description": structure.zone_analysis.zone_description,
        "zone_favors": structure.zone_analysis.zone_favors,
        "structure_allows_long": structure.can_trade_long,
        "structure_allows_short": structure.can_trade_short,
        "can_trade_long": structure_allows_long,
        "can_trade_short": structure_allows_short,
        "preferred_direction": structure.preferred_direction,
        "structure_narrative": structure.structure_narrative,
        "structure_guidance": structure.action_guidance,
        "session_phase": session_result.session_phase.value,
        "session_style": session_result.recommended_style.value,
        "session_permits": session_permits,
        "session_block_reason": session_block_reason,
        "ib_high": session_result.ib_high,
        "ib_low": session_result.ib_low,
        "ib_complete": session_result.ib_complete,
        "ib_extension": session_result.current_ib_extension,
        "range_spent_pct": session_result.range_spent_pct,
        "position_size_mult": session_result.position_size_mult,
        "signal_modified": session_result.signal_modified,
        "modification_reason": session_result.modification_reason,
        "vah_broken": vah_broken,
        "val_broken": val_broken,
        "early_session_tradable": early_session_tradable,
        "gap_type": structure.open_analysis.gap_type.value if structure.open_analysis else "none",
        "gap_size": structure.open_analysis.gap_size if structure.open_analysis else 0,
        "gap_size_atr": structure.open_analysis.gap_size_atr if structure.open_analysis else 0,
        "open_vs_ema": structure.open_analysis.open_vs_ema39 if structure.open_analysis else "unknown",
        "open_bias": structure.open_analysis.open_bias if structure.open_analysis else "neutral",
        "bar_type": bar_result.bar_type.value,
        "trend": bar_result.trend.value,
        "setup": bar_result.setup.value,
        "setup_quality": bar_result.setup_quality,
        "adjusted_quality": session_result.adjusted_quality,
        "bar_signal": bar_result.signal.value,
        "adjusted_signal": session_result.adjusted_signal.value,
        "bar_entry_now": bar_result.entry_now,
        "is_extended": bar_result.is_extended,
        "at_support": bar_result.at_support,
        "at_resistance": bar_result.at_resistance,
        "at_vwap": bar_result.at_vwap,
        "consecutive_bull": bar_result.consecutive_bull,
        "consecutive_bear": bar_result.consecutive_bear,
        "signal_reason": bar_result.signal_reason,
        "impulse_analysis": bar_result.impulse_analysis,
        "volume_analysis": bar_result.volume_analysis,
        "location_analysis": bar_result.location_analysis,
        "two_bar_pattern": bar_result.two_bar_pattern,
        "consolidation": bar_result.consolidation,
        "consolidation_state": bar_result.consolidation.state.value if bar_result.consolidation else "none",
        "trade_decision": trade_decision,
        "execute_now": trade_decision.execute_now,
        "direction": trade_decision.direction,
        "entry_timing": trade_decision.entry_timing,
        "action": trade_decision.action,
        "trigger_price": trade_decision.trigger_price,
        "stop_price": trade_decision.stop_price,
        "target_price": trade_decision.target_price,
        "long_targets": stop_target.get("long_targets", []),
        "short_targets": stop_target.get("short_targets", []),
        "target_escalated": stop_target.get("target_escalated", False),
        "escalation_reason": stop_target.get("escalation_reason"),
        "original_target": stop_target.get("original_target"),
        "original_target_barrier": stop_target.get("original_target_barrier"),
        "risk_reward": trade_decision.risk_reward,
        "blocked_by": trade_decision.blocked_by,
        "red_bar_blocks_long": red_bar_blocks_long,
        "red_bar_exception": red_bar_exception,
        "ema20_blocks_long": ema20_blocks_long,
        "daily_ema20": daily_ema20,
        "candle_ema20": candle_ema20,
        "rules_applied": rules_applied,
        "reasoning_chain": reasoning_chain,
        "barriers": [str(b) for b in structure.barrier_analysis.barriers[:15]],
        "active_resistance": [str(b) for b in structure.barrier_analysis.active_resistance],
        "active_support": [str(b) for b in structure.barrier_analysis.active_support],
        "nearest_resistance": str(structure.barrier_analysis.nearest_resistance) if structure.barrier_analysis.nearest_resistance else None,
        "nearest_support": str(structure.barrier_analysis.nearest_support) if structure.barrier_analysis.nearest_support else None,
        "session_bar_analyzer": session_bar_analyzer,
        "session_result": session_result,
    }


# def _build_action_string(execute_now: bool, direction: str, entry_timing: str,
#                          bar_result: BarAnalysisResult, blocked_by: str,
#                          session_result: SessionAwareResult) -> str:
#     """Build human-readable action string with session context"""
#     phase_emoji = {
#         "initial_balance": "🔒", "early_session": "⚠️", "opening": "🌅",
#         "trend": "📈", "strong_trend": "🚀", "ib_extension": "💥",
#         "breakout": "⚡", "balance": "⚖️", "rotation": "🔄",
#         "mean_revert": "↩️", "late_session": "⏰", "unknown": "❓"
#     }.get(session_result.session_phase.value, "")
#
#     if execute_now:
#         return f"✅ ENTER {direction.upper()} NOW {phase_emoji} | {bar_result.setup.value} Q:{session_result.adjusted_quality:.0f}"
#     elif entry_timing == "wait_trigger":
#         trigger = f" @ {bar_result.trigger_price:.2f}" if bar_result.trigger_price else ""
#         return f"⏳ WAIT FOR {direction.upper()}{trigger} {phase_emoji} | {bar_result.setup.value}"
#     elif entry_timing == "wait_setup":
#         return f"👀 WATCH {direction.upper()} {phase_emoji} - waiting for setup"
#     elif blocked_by:
#         return f"❌ NO TRADE {phase_emoji}: {blocked_by}"
#     else:
#         return f"❌ NO TRADE {phase_emoji}: No opportunity"
def _build_action_string(execute_now: bool, direction: str, entry_timing: str,
                         bar_result: BarAnalysisResult, blocked_by: str,
                         session_result: SessionAwareResult) -> str:
    """Build human-readable action string with session context"""
    phase_label = {
        "initial_balance": "[IB]", "early_session": "[EARLY]", "opening": "[OPEN]",
        "trend": "[TREND]", "strong_trend": "[STRONG]", "ib_extension": "[IB-EXT]",
        "breakout": "[BKOUT]", "balance": "[BAL]", "rotation": "[ROT]",
        "mean_revert": "[REVERT]", "late_session": "[LATE]", "unknown": "[?]"
    }.get(session_result.session_phase.value, "")

    if execute_now:
        return f">> ENTER {direction.upper()} NOW {phase_label} | {bar_result.setup.value} Q:{session_result.adjusted_quality:.0f}"
    elif entry_timing == "wait_trigger":
        trigger = f" @ {bar_result.trigger_price:.2f}" if bar_result.trigger_price else ""
        return f".. WAIT FOR {direction.upper()}{trigger} {phase_label} | {bar_result.setup.value}"
    elif entry_timing == "wait_setup":
        return f"-- WATCH {direction.upper()} {phase_label} - waiting for setup"
    elif blocked_by:
        return f"XX NO TRADE {phase_label}: {blocked_by}"
    else:
        return f"XX NO TRADE {phase_label}: No opportunity"

def _empty_result(reason: str) -> Dict:
    """Return empty result"""
    empty_decision = TradeDecision(
        structure_permits=False, session_permits=False, session_phase="unknown",
        direction="none", entry_timing="none", action=f"{reason}",
        blocked_by=reason, reasoning_chain=[reason]
    )
    return {
        "bars_analyzed": 0, "early_session": True, "reason": reason,
        "trade_decision": empty_decision, "execute_now": False,
        "direction": "none", "entry_timing": "none",
        "action": f"{reason}", "blocked_by": reason, "reasoning_chain": [reason],
    }


# =============================================================================
# HELPER: WRITE FULL ANALYSIS TO LOG
# =============================================================================

def write_analysis_to_log(result: Dict, notes: List[str], prefix: str = "",
                           include_structure: bool = True,
                          include_barriers: bool = False) -> None:
    """
    Write full integrated analysis result to log notes.

    Args:
        result: Result dict from analyze_integrated()
        notes: List to append log lines to
        prefix: Line prefix for indentation
        include_structure: Include full structure breakdown
        include_barriers: Include all barrier details
    """
    notes.append(f"{prefix}[INTEGRATED_ANALYSIS] ========================================")
    notes.append(f"{prefix}[INTEGRATED_ANALYSIS] bars={result['bars_analyzed']} early={result['early_session']}")
    notes.append(f"{prefix}[INTEGRATED_ANALYSIS] action={result['action']}")


    # Trade decision details
    if result.get('trade_decision'):
        result['trade_decision'].write_to(notes, prefix=prefix, include_components=True)

    # Structure details
    if include_structure and result.get('structure'):
        result['structure'].write_to(notes, prefix=prefix, include_components=include_barriers)