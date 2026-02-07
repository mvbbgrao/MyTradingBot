"""
BarAnalyzer + SessionContext Integration (FIXED)

This module integrates SessionContext phase awareness into BarAnalyzer
to produce phase-adjusted trading signals.

FIXES:
- Added "Inside IB" position detection for directional preference
- Added quality requirements for middle-of-IB trades
- Proper prefer_direction based on position within IB range

Usage:
    from bar_analyzer_enhanced import BarAnalyzer
    from session_context import SessionContextBuilder, get_phase_adjustment
    from bar_analyzer_session_integration import SessionAwareBarAnalyzer

    analyzer = SessionAwareBarAnalyzer()
    result = analyzer.analyze(candles, session_ctx, ema, atr, ...)
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from enum import Enum

# Import from enhanced bar analyzer
from trading.bar_analyzer_enhanced import (
    BarAnalyzer, BarAnalyzerConfig, BarAnalysisResult,
    BarType, TwoBarPattern, TwoBarAnalysis,
    SetupType, EntrySignal, TrendState,
    VolumeConfirmation, VolumeAnalysis,
    ConsolidationState, ConsolidationAnalysis
)

# Import from session context
from trading.session_context import (
    SessionContext, SessionContextBuilder, SessionConfig,
    SessionPhase, PhaseTradeStyle, PhaseAdjustment,
    get_phase_adjustment
)


# =============================================================================
# ENHANCED RESULT WITH SESSION CONTEXT
# =============================================================================

@dataclass
class SessionAwareResult:
    """
    Extended BarAnalysisResult with session phase context and adjustments.
    """
    # Original bar analysis
    bar_analysis: BarAnalysisResult

    # Session context
    session_phase: SessionPhase
    phase_confidence: float
    recommended_style: PhaseTradeStyle

    # Adjustments applied
    adjustment: PhaseAdjustment

    # Adjusted values
    adjusted_quality: float             # Setup quality after phase adjustment
    adjusted_signal: EntrySignal        # May be changed based on phase
    signal_modified: bool               # Was signal modified by phase?
    modification_reason: str            # Why signal was modified

    # Phase-specific context
    ib_high: float
    ib_low: float
    ib_complete: bool
    current_ib_extension: str
    range_spent_pct: float

    # Trade guidance
    position_size_mult: float           # Suggested position size multiplier
    prefer_direction: str               # Preferred direction per phase
    avoid_direction: str                # Direction to avoid per phase

    def __str__(self) -> str:
        phase_tag = f"[{self.session_phase.value}]"
        adj_tag = " (ADJ)" if self.signal_modified else ""

        if self.bar_analysis.entry_now:
            return (f"✅ {phase_tag} {self.adjusted_signal.value.upper()} NOW{adj_tag} | "
                    f"Q:{self.adjusted_quality:.0f} | {self.bar_analysis.setup.value}")
        elif self.adjusted_signal in [EntrySignal.WAIT_LONG, EntrySignal.WAIT_SHORT]:
            return (f"⏳ {phase_tag} {self.adjusted_signal.value.upper()}{adj_tag} | "
                    f"Q:{self.adjusted_quality:.0f} | {self.bar_analysis.setup.value}")
        else:
            return (f"❌ {phase_tag} NO TRADE | {self.bar_analysis.trend.value} | "
                    f"{self.modification_reason or self.bar_analysis.signal_reason}")

    def write_to(self, notes: List[str], prefix: str = "") -> None:
        """Write comprehensive log output"""
        p = prefix

        notes.append(f"{p}{'='*70}")
        notes.append(f"{p}[SESSION_AWARE_RESULT]")
        notes.append(f"{p}{'='*70}")

        # Phase context
        notes.append(f"{p}[PHASE] type={self.session_phase.value} confidence={self.phase_confidence:.0f} style={self.recommended_style.value}")
        notes.append(f"{p}[IB] complete={self.ib_complete} high={self.ib_high:.2f} low={self.ib_low:.2f} extension={self.current_ib_extension}")
        notes.append(f"{p}[RANGE] spent={self.range_spent_pct:.1f}%")

        # Adjustment
        notes.append(f"{p}[ADJUST] quality_mult={self.adjustment.quality_multiplier:.2f} size_mult={self.position_size_mult:.2f}")
        notes.append(f"{p}[ADJUST] prefer={self.prefer_direction} avoid={self.avoid_direction} style={self.adjustment.entry_aggressiveness}")

        # Signal result
        notes.append(f"{p}[SIGNAL] original={self.bar_analysis.signal.value} adjusted={self.adjusted_signal.value} modified={self.signal_modified}")
        notes.append(f"{p}[QUALITY] original={self.bar_analysis.setup_quality:.1f} adjusted={self.adjusted_quality:.1f}")

        if self.signal_modified:
            notes.append(f"{p}[MODIFY_REASON] {self.modification_reason}")

        notes.append(f"{p}---")

        # Include underlying bar analysis
        self.bar_analysis.write_to(notes, prefix=p, include_components=True)

    def to_log_dict(self) -> Dict:
        """Return as flat dictionary for JSON logging"""
        base = self.bar_analysis.to_log_dict()

        # Add session-aware fields
        base.update({
            "session_phase": self.session_phase.value,
            "phase_confidence": round(self.phase_confidence, 1),
            "trade_style": self.recommended_style.value,

            "adjusted_signal": self.adjusted_signal.value,
            "adjusted_quality": round(self.adjusted_quality, 1),
            "signal_modified": self.signal_modified,
            "modification_reason": self.modification_reason,

            "ib_complete": self.ib_complete,
            "ib_high": round(self.ib_high, 2) if self.ib_high != float("-inf") else None,
            "ib_low": round(self.ib_low, 2) if self.ib_low != float("inf") else None,
            "ib_extension": self.current_ib_extension,
            "range_spent_pct": round(self.range_spent_pct, 1),

            "position_size_mult": round(self.position_size_mult, 2),
            "prefer_direction": self.prefer_direction,
            "avoid_direction": self.avoid_direction,
        })

        return base

    def to_one_liner(self) -> str:
        """Compact single-line summary"""
        adj_tag = "*" if self.signal_modified else ""
        return (f"PHASE={self.session_phase.value} | "
                f"SIG={self.adjusted_signal.value}{adj_tag} | "
                f"Q={self.adjusted_quality:.0f} | "
                f"IB={self.current_ib_extension} | "
                f"RNG={self.range_spent_pct:.0f}% | "
                f"SIZE={self.position_size_mult:.1f}x")


# =============================================================================
# INSIDE IB POSITION HELPER
# =============================================================================

@dataclass
class IBPositionInfo:
    """Information about price position within IB range"""
    inside_ib: bool                     # Is price inside IB range?
    position_pct: float                 # 0 = at low, 1 = at high, 0.5 = middle
    near_low: bool                      # Within 25% of low edge
    near_high: bool                     # Within 25% of high edge
    in_middle: bool                     # In middle 50%
    prefer_direction: str               # "long" if near low, "short" if near high, "none" if middle
    avoid_direction: str                # Opposite of prefer, or "none"
    quality_penalty: float              # 1.0 = no penalty, <1.0 = penalize


def get_ib_position_info(ctx: SessionContext, current_price: float) -> IBPositionInfo:
    """
    Calculate position within IB range and derive directional preference.

    Args:
        ctx: SessionContext with IB high/low
        current_price: Current price to check

    Returns:
        IBPositionInfo with position details and directional guidance
    """
    # Default - not inside IB
    if not ctx.ib_complete:
        return IBPositionInfo(
            inside_ib=False, position_pct=0.5, near_low=False, near_high=False,
            in_middle=True, prefer_direction="none", avoid_direction="none",
            quality_penalty=1.0
        )

    ib_high = ctx.ib_high
    ib_low = ctx.ib_low
    ib_range = ib_high - ib_low
    ib_mid = (ib_high + ib_low) / 2

    if ib_range <= 1e-9:
        return IBPositionInfo(
            inside_ib=False, position_pct=0.5, near_low=False, near_high=False,
            in_middle=True, prefer_direction="none", avoid_direction="none",
            quality_penalty=1.0
        )

    # Check if inside IB
    inside_ib = ib_low <= current_price <= ib_high

    if not inside_ib:
        # Outside IB - determine which side
        if current_price > ib_high:
            return IBPositionInfo(
                inside_ib=False, position_pct=1.0, near_low=False, near_high=False,
                in_middle=False, prefer_direction="long", avoid_direction="short",
                quality_penalty=1.0
            )
        else:
            return IBPositionInfo(
                inside_ib=False, position_pct=0.0, near_low=False, near_high=False,
                in_middle=False, prefer_direction="short", avoid_direction="long",
                quality_penalty=1.0
            )

    # Inside IB - calculate position
    position_pct = (current_price - ib_low) / ib_range

    # Edge thresholds
    edge_threshold = 0.10  # Within 10% of edge

    near_low = position_pct <= edge_threshold
    near_high = position_pct >= (1.0 - edge_threshold)
    in_middle = not near_low and not near_high

    # Directional preference based on position
    if near_low:
        prefer_direction = "long"
        avoid_direction = "short"
        quality_penalty = 1.0  # At edge - no penalty
    elif near_high:
        prefer_direction = "short"
        avoid_direction = "long"
        quality_penalty = 1.0  # At edge - no penalty
    else:
        prefer_direction = "none"
        avoid_direction = "none"
        quality_penalty = 0.85  # In middle - penalize

    return IBPositionInfo(
        inside_ib=inside_ib,
        position_pct=position_pct,
        near_low=near_low,
        near_high=near_high,
        in_middle=in_middle,
        prefer_direction=prefer_direction,
        avoid_direction=avoid_direction,
        quality_penalty=quality_penalty
    )


# =============================================================================
# SESSION-AWARE BAR ANALYZER
# =============================================================================

class SessionAwareBarAnalyzer:
    """
    BarAnalyzer with integrated SessionContext awareness.

    Applies phase-based adjustments to:
    - Setup quality scores
    - Signal aggressiveness
    - Directional preferences
    - Position sizing suggestions
    """

    def __init__(self,
                 bar_config: BarAnalyzerConfig = None,
                 session_config: SessionConfig = None):
        self.bar_analyzer = BarAnalyzer(bar_config)
        self.session_builder = SessionContextBuilder(session_config)
        self._session_ctx: Optional[SessionContext] = None

    def create_session(self,
                       session_date: str = "",
                       prior_close: float = 0.0,
                       daily_atr: float = 0.0,
                       bar_timeframe_minutes: int = 15) -> SessionContext:
        """Create a new session context for a new trading day"""
        self._session_ctx = self.session_builder.create(
            session_date=session_date,
            prior_close=prior_close,
            daily_atr=daily_atr,
            bar_timeframe_minutes=bar_timeframe_minutes
        )
        return self._session_ctx

    def analyze(
        self,
        candles: List,
        ema: float,
        ema39_upper: float,
        ema39_lower: float,
        prior_high: float,
        prior_low: float,
        daily_atr: float,
        bar_timeframe_minutes: int,
        session_date: str = "",
        vwap: float = None,
        support_levels: List[float] = None,
        resistance_levels: List[float] = None,
        prior_day_close: float = None,
        session_ctx: SessionContext = None
    ) -> SessionAwareResult:
        """
        Analyze candles with session phase awareness.

        Args:
            candles: List of candle objects
            ema: EMA value (e.g., EMA39)
            ema39_upper: Upper EMA band
            ema39_lower: Lower EMA band
            prior_high: Prior day high
            prior_low: Prior day low
            daily_atr: Daily ATR
            bar_timeframe_minutes: Candle timeframe
            session_date: Session date string
            vwap: VWAP value
            support_levels: Support prices
            resistance_levels: Resistance prices
            prior_day_close: Yesterday's close
            session_ctx: Existing SessionContext (or will create/update internal one)

        Returns:
            SessionAwareResult with phase-adjusted signals
        """
        idx = len(candles) - 1

        # Update or create session context
        if session_ctx:
            self._session_ctx = session_ctx
        elif self._session_ctx is None:
            self._session_ctx = self.create_session(
                session_date=session_date,
                prior_close=prior_day_close or 0,
                daily_atr=daily_atr,
                bar_timeframe_minutes=bar_timeframe_minutes
            )

        # Update session context with current bar
        if self._session_ctx.current_bar_idx == idx - 1:
            self._session_ctx = self.session_builder.update(
                self._session_ctx, candles, idx, ema, ema39_upper, ema39_lower, prior_high, prior_low)
        else:
            # If created internally, update for all bars up to idx
            for i in range(idx + 1):
                self._session_ctx = self.session_builder.update(
                    self._session_ctx, candles, i, ema, ema39_upper, ema39_lower, prior_high, prior_low)

        # Add IB levels to support/resistance if IB complete
        enhanced_support = list(support_levels) if support_levels else []
        enhanced_resistance = list(resistance_levels) if resistance_levels else []

        if self._session_ctx.ib_complete  :
            # if len(candles) > self._session_ctx.ib_bars * 2 :
            #     if candles[-1].close > self._session_ctx.ib_high:
            #         if self._session_ctx.ib_low not in enhanced_support:
            #             enhanced_support.append(self._session_ctx.ib_low)
            #         if self._session_ctx.ib_high not in enhanced_support:
            #             enhanced_support.append(self._session_ctx.ib_high)
            #     elif candles[-1].close < self._session_ctx.ib_low:
            #         if self._session_ctx.ib_high not in enhanced_resistance:
            #             enhanced_resistance.append(self._session_ctx.ib_high)
            #         if self._session_ctx.ib_low not in enhanced_resistance:
            #             enhanced_resistance.append(self._session_ctx.ib_low)
            #     else:
            #         if self._session_ctx.ib_high not in enhanced_resistance:
            #             enhanced_resistance.append(self._session_ctx.ib_high)
            #         if self._session_ctx.ib_low not in enhanced_support:
            #             enhanced_support.append(self._session_ctx.ib_low)
            if candles[-1].close > self._session_ctx.ib_mid:
                if self._session_ctx.ib_mid not in enhanced_support:
                    enhanced_support.append(self._session_ctx.ib_mid)
            else:
                if self._session_ctx.ib_mid not in enhanced_resistance:
                    enhanced_resistance.append(self._session_ctx.ib_mid)

        # Get base bar analysis
        bar_result = self.bar_analyzer.analyze(
            candles=candles,
            ema=ema,
            support_levels=enhanced_support,
            resistance_levels=enhanced_resistance,
            prior_day_close=prior_day_close,
            bar_timeframe_minutes=bar_timeframe_minutes
        )

        # Get phase adjustment
        adjustment = get_phase_adjustment(self._session_ctx)

        # Get IB position info for Inside IB handling
        current_price = candles[-1].close if candles else 0
        ib_position = get_ib_position_info(self._session_ctx, current_price)

        # Apply adjustments
        adjusted_result = self._apply_phase_adjustments(current_price,
            bar_result, self._session_ctx, adjustment, ib_position
        )

        return adjusted_result

    def check_ib_structure_for_long(self, ctx: SessionContext, current_price: float) -> dict:
        """
        Check if IB structure permits long entry.
        """
        if not ctx.ib_complete:
            return {'allow_long': True, 'reason': 'IB not complete', 'structure': 'forming'}

        ib_high = ctx.ib_high
        ib_low = ctx.ib_low
        ib_range = ib_high - ib_low
        ib_mid = ctx.ib_mid if hasattr(ctx, 'ib_mid') else (ib_high + ib_low) / 2

        if ib_range <= 1e-9:
            return {'allow_long': True, 'reason': 'IB range too small', 'structure': 'invalid'}

        # Extension levels
        ib_ext_1_down = ib_low - ib_range
        ib_ext_2_down = ib_low - (2 * ib_range)

        # Break direction
        broke_down = ctx.lod < ib_low
        broke_up = ctx.hod > ib_high

        # Extension hits
        hit_ext_1_down = ctx.lod <= ib_ext_1_down
        hit_ext_2_down = ctx.lod <= ib_ext_2_down

        # Current position
        price_above_ib_mid = current_price > ib_mid

        # =================================================================
        # LOGIC
        # =================================================================

        if broke_down and (hit_ext_1_down or hit_ext_2_down):
            ext_hit = "2x" if hit_ext_2_down else "1x"

            if current_price < ib_low:
                return {
                    'allow_long': False,
                    'reason': f"IB broke down, hit {ext_hit} ext, below IB low",
                    'structure': 'bearish_extended'
                }
            elif not price_above_ib_mid:
                return {
                    'allow_long': False,
                    'reason': f"IB broke down, hit {ext_hit} ext, below IB mid",
                    'structure': 'bearish_extended'
                }
            else:
                return {
                    'allow_long': True,
                    'reason': f"IB broke down, hit {ext_hit} ext, reclaimed IB mid",
                    'structure': 'bearish_reclaiming'
                }

        elif broke_down:
            if not price_above_ib_mid:
                return {
                    'allow_long': False,
                    'reason': "IB broke down, below IB mid",
                    'structure': 'bearish_shallow'
                }
            return {
                'allow_long': True,
                'reason': "IB broke down shallow, above IB mid",
                'structure': 'bearish_shallow'
            }

        elif broke_up:
            if price_above_ib_mid:
                return {
                    'allow_long': True,
                    'reason': "IB broke up, bullish",
                    'structure': 'bullish'
                }
            return {
                'allow_long': False,
                'reason': "IB broke up but failed, below IB mid",
                'structure': 'bullish_failed'
            }

        return {'allow_long': True, 'reason': "Inside IB", 'structure': 'inside_ib'}
    def _apply_phase_adjustments(
        self,
        current_price : float,
        bar_result: BarAnalysisResult,
        ctx: SessionContext,
        adjustment: PhaseAdjustment,
        ib_position: IBPositionInfo
    ) -> SessionAwareResult:
        """
        Apply session phase adjustments to bar analysis result.

        FIXED: Added ib_position parameter for Inside IB handling.
        """
        # Adjust quality
        adjusted_quality = bar_result.setup_quality * adjustment.quality_multiplier
        adjusted_quality = max(0, min(100, adjusted_quality))

        # Start with original signal
        adjusted_signal = bar_result.signal
        signal_modified = False
        modification_reason = ""

        # Track final prefer/avoid directions (may be overridden by IB position)
        final_prefer_direction = adjustment.prefer_direction
        final_avoid_direction = adjustment.avoid_direction

        # =====================================================================
        # PHASE-BASED SIGNAL BLOCKING
        # =====================================================================

        # INITIAL_BALANCE: Block ALL trades
        # if ctx.phase == SessionPhase.INITIAL_BALANCE:
        #     if bar_result.signal != EntrySignal.NO_TRADE:
        #         adjusted_signal = EntrySignal.NO_TRADE
        #         signal_modified = True
        #         modification_reason = "IB forming - NO TRADE"
        #     return SessionAwareResult(
        #         bar_analysis=bar_result,
        #         session_phase=ctx.phase,
        #         phase_confidence=ctx.phase_confidence,
        #         recommended_style=ctx.recommended_style,
        #         adjustment=adjustment,
        #         adjusted_quality=0,  # Force 0 quality during IB
        #         adjusted_signal=adjusted_signal,
        #         signal_modified=signal_modified,
        #         modification_reason=modification_reason,
        #         ib_high=ctx.ib_high,
        #         ib_low=ctx.ib_low,
        #         ib_complete=ctx.ib_complete,
        #         current_ib_extension=ctx.current_ib_extension,
        #         range_spent_pct=ctx.range_spent_pct,
        #         position_size_mult=0,
        #         prefer_direction="none",
        #         avoid_direction="none",
        #     )
        # INITIAL_BALANCE: Allow trades with penalty if configured
        if ctx.phase == SessionPhase.INITIAL_BALANCE:
            cfg = self.session_builder.config

            if not cfg.allow_ib_trades:
                # Original behavior - block all trades
                if bar_result.signal != EntrySignal.NO_TRADE:
                    adjusted_signal = EntrySignal.NO_TRADE
                    signal_modified = True
                    modification_reason = "IB forming - NO TRADE"
                return SessionAwareResult(
                    bar_analysis=bar_result,
                    session_phase=ctx.phase,
                    phase_confidence=ctx.phase_confidence,
                    recommended_style=ctx.recommended_style,
                    adjustment=adjustment,
                    adjusted_quality=0,
                    adjusted_signal=adjusted_signal,
                    signal_modified=signal_modified,
                    modification_reason=modification_reason,
                    ib_high=ctx.ib_high,
                    ib_low=ctx.ib_low,
                    ib_complete=ctx.ib_complete,
                    current_ib_extension=ctx.current_ib_extension,
                    range_spent_pct=ctx.range_spent_pct,
                    position_size_mult=0,
                    prefer_direction="none",
                    avoid_direction="none",
                )

            # IB trades allowed - apply penalties
            penalized_quality = bar_result.setup_quality * cfg.ib_quality_penalty

            if bar_result.setup_quality < cfg.ib_min_quality:
                # Quality too low for IB trade
                adjusted_signal = EntrySignal.NO_TRADE
                signal_modified = True
                modification_reason = f"IB: quality {bar_result.setup_quality:.0f} < {cfg.ib_min_quality:.0f} threshold"
                final_quality = 0
                position_mult = 0
            else:
                # Allow the trade with penalty
                adjusted_signal = bar_result.signal
                signal_modified = True
                modification_reason = f"IB trade: quality {bar_result.setup_quality:.0f} → {penalized_quality:.0f}"
                final_quality = penalized_quality
                position_mult = cfg.ib_position_mult

            return SessionAwareResult(
                bar_analysis=bar_result,
                session_phase=ctx.phase,
                phase_confidence=ctx.phase_confidence,
                recommended_style=ctx.recommended_style,
                adjustment=adjustment,
                adjusted_quality=final_quality,
                adjusted_signal=adjusted_signal,
                signal_modified=signal_modified,
                modification_reason=modification_reason,
                ib_high=ctx.ib_high,
                ib_low=ctx.ib_low,
                ib_complete=ctx.ib_complete,
                current_ib_extension=ctx.current_ib_extension,
                range_spent_pct=ctx.range_spent_pct,
                position_size_mult=position_mult,
                prefer_direction=adjustment.prefer_direction,
                avoid_direction=adjustment.avoid_direction,
            )

        # =====================================================================
        # NEW: INSIDE IB HANDLING
        # =====================================================================
        if ib_position.inside_ib and ctx.ib_complete:
            # Override prefer/avoid based on IB position
            if ib_position.prefer_direction != "none":
                final_prefer_direction = ib_position.prefer_direction
                final_avoid_direction = ib_position.avoid_direction

            # Apply quality penalty for middle-of-IB
            if ib_position.in_middle:
                adjusted_quality *= ib_position.quality_penalty

                # In middle of IB - require higher quality threshold
                min_quality_in_ib_middle = 70

                if adjusted_quality < min_quality_in_ib_middle:
                    adjusted_signal = EntrySignal.NO_TRADE
                    signal_modified = True
                    modification_reason = (f"Inside IB middle ({ib_position.position_pct:.0%}) - "
                                          f"quality {adjusted_quality:.0f} < {min_quality_in_ib_middle}")

                    return SessionAwareResult(
                        bar_analysis=bar_result,
                        session_phase=ctx.phase,
                        phase_confidence=ctx.phase_confidence,
                        recommended_style=ctx.recommended_style,
                        adjustment=adjustment,
                        adjusted_quality=adjusted_quality,
                        adjusted_signal=adjusted_signal,
                        signal_modified=signal_modified,
                        modification_reason=modification_reason,
                        ib_high=ctx.ib_high,
                        ib_low=ctx.ib_low,
                        ib_complete=ctx.ib_complete,
                        current_ib_extension=ctx.current_ib_extension,
                        range_spent_pct=ctx.range_spent_pct,
                        position_size_mult=0.7,  # Reduced size for middle
                        prefer_direction=final_prefer_direction,
                        avoid_direction=final_avoid_direction,
                    )

            # At IB edge - check if signal direction matches position
            is_long = bar_result.signal in [EntrySignal.ENTER_LONG, EntrySignal.WAIT_LONG]
            is_short = bar_result.signal in [EntrySignal.ENTER_SHORT, EntrySignal.WAIT_SHORT]

            at_ib = False
            if ctx.bar_timeframe_minutes == 5:
                at_ib = ctx.current_bar_idx + 1 < ctx.ib_bars * 2

                # Block trades against edge position
            if ib_position.near_low and is_short and not at_ib:
                adjusted_signal = EntrySignal.NO_TRADE
                signal_modified = True
                modification_reason = f"Inside IB near low ({ib_position.position_pct:.0%}) - avoid shorts"
                adjusted_quality = 0

                return SessionAwareResult(
                    bar_analysis=bar_result,
                    session_phase=ctx.phase,
                    phase_confidence=ctx.phase_confidence,
                    recommended_style=ctx.recommended_style,
                    adjustment=adjustment,
                    adjusted_quality=adjusted_quality,
                    adjusted_signal=adjusted_signal,
                    signal_modified=signal_modified,
                    modification_reason=modification_reason,
                    ib_high=ctx.ib_high,
                    ib_low=ctx.ib_low,
                    ib_complete=ctx.ib_complete,
                    current_ib_extension=ctx.current_ib_extension,
                    range_spent_pct=ctx.range_spent_pct,
                    position_size_mult=0,
                    prefer_direction=final_prefer_direction,
                    avoid_direction=final_avoid_direction,
                )

            if ib_position.near_high and is_long and not at_ib:
                adjusted_signal = EntrySignal.NO_TRADE
                signal_modified = True
                modification_reason = f"Inside IB near high ({ib_position.position_pct:.0%}) - avoid longs"
                adjusted_quality = 0

                return SessionAwareResult(
                    bar_analysis=bar_result,
                    session_phase=ctx.phase,
                    phase_confidence=ctx.phase_confidence,
                    recommended_style=ctx.recommended_style,
                    adjustment=adjustment,
                    adjusted_quality=adjusted_quality,
                    adjusted_signal=adjusted_signal,
                    signal_modified=signal_modified,
                    modification_reason=modification_reason,
                    ib_high=ctx.ib_high,
                    ib_low=ctx.ib_low,
                    ib_complete=ctx.ib_complete,
                    current_ib_extension=ctx.current_ib_extension,
                    range_spent_pct=ctx.range_spent_pct,
                    position_size_mult=0,
                    prefer_direction=final_prefer_direction,
                    avoid_direction=final_avoid_direction,
                )
        # =====================================================================
        # IB BREAK STRUCTURE CHECK
        # =====================================================================

        is_long_signal = bar_result.signal in [EntrySignal.ENTER_LONG, EntrySignal.WAIT_LONG]

        if ctx.ib_complete and is_long_signal:
            ib_structure = self.check_ib_structure_for_long(ctx, current_price)

            if not ib_structure['allow_long']:
                return SessionAwareResult(
                    bar_analysis=bar_result,
                    session_phase=ctx.phase,
                    phase_confidence=ctx.phase_confidence,
                    recommended_style=ctx.recommended_style,
                    adjustment=adjustment,
                    adjusted_quality=0,
                    adjusted_signal=EntrySignal.NO_TRADE,
                    signal_modified=True,
                    modification_reason=f"IB Structure: {ib_structure['reason']}",
                    ib_high=ctx.ib_high,
                    ib_low=ctx.ib_low,
                    ib_complete=ctx.ib_complete,
                    current_ib_extension=ctx.current_ib_extension,
                    range_spent_pct=ctx.range_spent_pct,
                    position_size_mult=0,
                    prefer_direction="none",
                    avoid_direction="long",
                )
        # =====================================================================
        # SIGNAL MODIFICATION LOGIC (existing)
        # =====================================================================

        # 1. Check if direction should be avoided
        if final_avoid_direction != "none" and not signal_modified:
            is_long = bar_result.signal in [EntrySignal.ENTER_LONG, EntrySignal.WAIT_LONG]
            is_short = bar_result.signal in [EntrySignal.ENTER_SHORT, EntrySignal.WAIT_SHORT]

            def _downgrade_enter_to_wait(sig: EntrySignal) -> EntrySignal:
                if sig == EntrySignal.ENTER_LONG:
                    return EntrySignal.WAIT_LONG
                if sig == EntrySignal.ENTER_SHORT:
                    return EntrySignal.WAIT_SHORT
                return sig

            avoid_hits = (
                    (final_avoid_direction == "long" and is_long) or
                    (final_avoid_direction == "short" and is_short)
            )

            if avoid_hits:
                # Always downgrade ENTER -> WAIT in avoided direction
                new_sig = _downgrade_enter_to_wait(bar_result.signal)
                if new_sig != bar_result.signal:
                    adjusted_signal = new_sig
                    signal_modified = True
                    modification_reason = f"Avoid {final_avoid_direction}: ENTER to WAIT ({ctx.phase.value})"
                    adjusted_quality = max(0, adjusted_quality - 10)
                else:
                    adjusted_signal = bar_result.signal
                    signal_modified = True
                    modification_reason = f"Avoid {final_avoid_direction}: keep WAIT ({ctx.phase.value})"
                    adjusted_quality = max(0, adjusted_quality - 5)

        # 2. Require confirmation in certain phases
        if adjustment.require_confirmation and not signal_modified:
            if bar_result.signal == EntrySignal.ENTER_LONG:
                adjusted_signal = EntrySignal.WAIT_LONG
                signal_modified = True
                modification_reason = f"{ctx.phase.value} requires confirmation"
            elif bar_result.signal == EntrySignal.ENTER_SHORT:
                adjusted_signal = EntrySignal.WAIT_SHORT
                signal_modified = True
                modification_reason = f"{ctx.phase.value} requires confirmation"

        # 3. Upgrade signals in strong trend phases if direction matches
        if ctx.phase in [SessionPhase.STRONG_TREND, SessionPhase.BREAKOUT]:
            if final_prefer_direction == "long" and bar_result.signal == EntrySignal.WAIT_LONG:
                if bar_result.setup_quality >= 60:
                    # Could upgrade to ENTER if conditions are right
                    pass  # Keep conservative for now
            elif final_prefer_direction == "short" and bar_result.signal == EntrySignal.WAIT_SHORT:
                if bar_result.setup_quality >= 60:
                    pass  # Keep conservative for now

        # 4. Early session - require higher quality
        if ctx.phase == SessionPhase.EARLY_SESSION:
            if adjusted_quality < 65:
                adjusted_signal = EntrySignal.NO_TRADE
                signal_modified = True
                modification_reason = "Early session - quality too low"

        # 5. Choppy/rotation phase - stricter requirements
        if ctx.phase == SessionPhase.ROTATION:
            if adjusted_quality < 75:
                adjusted_signal = EntrySignal.NO_TRADE
                signal_modified = True
                modification_reason = "Rotation phase - quality threshold not met"

        # =====================================================================
        # BUILD RESULT
        # =====================================================================

        return SessionAwareResult(
            bar_analysis=bar_result,

            # Session phase
            session_phase=ctx.phase,
            phase_confidence=ctx.phase_confidence,
            recommended_style=ctx.recommended_style,

            # Adjustment
            adjustment=adjustment,

            # Adjusted values
            adjusted_quality=adjusted_quality,
            adjusted_signal=adjusted_signal,
            signal_modified=signal_modified,
            modification_reason=modification_reason,

            # IB context
            ib_high=ctx.ib_high,
            ib_low=ctx.ib_low,
            ib_complete=ctx.ib_complete,
            current_ib_extension=ctx.current_ib_extension,
            range_spent_pct=ctx.range_spent_pct,

            # Trade guidance - use IB position overrides if applicable
            position_size_mult=adjustment.max_position_size,
            prefer_direction=final_prefer_direction,
            avoid_direction=final_avoid_direction,
        )

    def get_session_context(self) -> Optional[SessionContext]:
        """Get the current session context"""
        return self._session_ctx