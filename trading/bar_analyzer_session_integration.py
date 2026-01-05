"""
BarAnalyzer + SessionContext Integration

This module integrates SessionContext phase awareness into BarAnalyzer
to produce phase-adjusted trading signals.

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
        bar_timeframe_minutes : int,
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
            vwap: VWAP value
            support_levels: Support prices
            resistance_levels: Resistance prices
            prior_day_close: Yesterday's close
            session_ctx: Existing SessionContext (or will create/update internal one)
            daily_atr: Daily ATR for session context
        
        Returns:
            SessionAwareResult with phase-adjusted signals
        """
        idx = len(candles) - 1
        session_ctx_passed = True
        # Update or create session context
        if session_ctx:
            self._session_ctx = session_ctx
        elif self._session_ctx is None:
            session_ctx_passed = False
            self._session_ctx = self.create_session(
                session_date=session_date,
                prior_close=prior_day_close or 0,
                daily_atr=daily_atr,
                bar_timeframe_minutes=bar_timeframe_minutes
            )
        
        # Update session context with current bar
        if session_ctx_passed:
            self._session_ctx = self.session_builder.update(
                self._session_ctx, candles, idx, ema, ema39_upper, ema39_lower, prior_high, prior_low )
        else:
            # If created internally, update for all bars up to idx
            for i in range(idx + 1):
                self._session_ctx = self.session_builder.update(
                    self._session_ctx, candles, i, ema, ema39_upper, ema39_lower, prior_high, prior_low )
        
        # Add IB levels to support/resistance if IB complete
        enhanced_support = list(support_levels) if support_levels else []
        enhanced_resistance = list(resistance_levels) if resistance_levels else []
        
        if self._session_ctx.ib_complete  :
            if len(candles) > self._session_ctx.ib_bars * 2 :
                if candles[-1].close > self._session_ctx.ib_high:
                    if self._session_ctx.ib_low not in enhanced_support:
                        enhanced_support.append(self._session_ctx.ib_low)
                    if self._session_ctx.ib_high not in enhanced_support:
                        enhanced_support.append(self._session_ctx.ib_high)
                elif candles[-1].close < self._session_ctx.ib_low:
                    if self._session_ctx.ib_high not in enhanced_resistance:
                        enhanced_resistance.append(self._session_ctx.ib_high)
                    if self._session_ctx.ib_low not in enhanced_resistance:
                        enhanced_resistance.append(self._session_ctx.ib_low)
                else:
                    if self._session_ctx.ib_high not in enhanced_resistance:
                        enhanced_resistance.append(self._session_ctx.ib_high)
                    if self._session_ctx.ib_low not in enhanced_support:
                        enhanced_support.append(self._session_ctx.ib_low)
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
        
        # Apply adjustments
        adjusted_result = self._apply_phase_adjustments(
            bar_result, self._session_ctx, adjustment
        )
        
        return adjusted_result

    def _apply_phase_adjustments(
        self,
        bar_result: BarAnalysisResult,
        ctx: SessionContext,
        adjustment: PhaseAdjustment
    ) -> SessionAwareResult:
        """
        Apply session phase adjustments to bar analysis result.
        """
        # Adjust quality
        adjusted_quality = bar_result.setup_quality * adjustment.quality_multiplier
        adjusted_quality = max(0, min(100, adjusted_quality))
        
        # Start with original signal
        adjusted_signal = bar_result.signal
        signal_modified = False
        modification_reason = ""
        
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
        # SIGNAL MODIFICATION LOGIC
        # =====================================================================
        
        # 1. Check if direction should be avoided
        if adjustment.avoid_direction != "none" and not signal_modified:
            is_long = bar_result.signal in [EntrySignal.ENTER_LONG, EntrySignal.WAIT_LONG]
            is_short = bar_result.signal in [EntrySignal.ENTER_SHORT, EntrySignal.WAIT_SHORT]

            def _downgrade_enter_to_wait(sig: EntrySignal) -> EntrySignal:
                if sig == EntrySignal.ENTER_LONG:
                    return EntrySignal.WAIT_LONG
                if sig == EntrySignal.ENTER_SHORT:
                    return EntrySignal.WAIT_SHORT
                return sig

            avoid_hits = (
                    (adjustment.avoid_direction == "long" and is_long) or
                    (adjustment.avoid_direction == "short" and is_short)
            )

            if avoid_hits:
                # Always downgrade ENTER -> WAIT in avoided direction
                new_sig = _downgrade_enter_to_wait(bar_result.signal)
                if new_sig != bar_result.signal:
                    adjusted_signal = new_sig
                    signal_modified = True
                    modification_reason = f"Avoid {adjustment.avoid_direction}: ENTER to WAIT ({ctx.phase.value})"
                    # Moderate haircut: we’re asking for more proof
                    adjusted_quality = max(0, adjusted_quality - 10)
                else:
                    # Already WAIT in avoided direction: keep WAIT, just reflect it  small haircut
                    adjusted_signal = bar_result.signal
                    signal_modified = True
                    modification_reason = f"Avoid {adjustment.avoid_direction}: keep WAIT ({ctx.phase.value})"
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
            if adjustment.prefer_direction == "long" and bar_result.signal == EntrySignal.WAIT_LONG:
                if bar_result.setup_quality >= 60:
                    # Could upgrade to ENTER if conditions are right
                    pass  # Keep conservative for now
            elif adjustment.prefer_direction == "short" and bar_result.signal == EntrySignal.WAIT_SHORT:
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
            
            # Trade guidance
            position_size_mult=adjustment.max_position_size,
            prefer_direction=adjustment.prefer_direction,
            avoid_direction=adjustment.avoid_direction,
        )

    def get_session_context(self) -> Optional[SessionContext]:
        """Get the current session context"""
        return self._session_ctx


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

# def quick_session_analyze(
#     candles: List,
#     ema: float,
#     atr: float,
#     daily_atr: float,
#     vwap: float = None,
#     support_levels: List[float] = None,
#     resistance_levels: List[float] = None,
#     prior_day_close: float = None,
#     bar_timeframe_minutes: int = 15
# ) -> Tuple[SessionAwareResult, SessionContext]:
#     """
#     Quick one-shot analysis with automatic session context creation.
#
#     Returns:
#         (SessionAwareResult, SessionContext)
#     """
#     analyzer = SessionAwareBarAnalyzer()
#
#     # Create session
#     ctx = analyzer.create_session(
#         prior_close=prior_day_close or candles[0].open if candles else 0,
#         daily_atr=daily_atr,
#         bar_timeframe_minutes=bar_timeframe_minutes
#     )
#
#     # Update session for all bars
#     for i in range(len(candles)):
#         ctx = analyzer.session_builder.update(ctx, candles, i, vwap)
#
#     # Get final analysis
#     result = analyzer.analyze(
#         candles=candles,
#         ema=ema,
#         atr=atr,
#         vwap=vwap,
#         support_levels=support_levels,
#         resistance_levels=resistance_levels,
#         prior_day_close=prior_day_close,
#         session_ctx=ctx,
#         daily_atr=daily_atr
#     )
#
#     return result, ctx
#
#
# # =============================================================================
# # USAGE EXAMPLE
# # =============================================================================
#
# if __name__ == "__main__":
#     from dataclasses import dataclass as dc
#
#     @dc
#     class MockCandle:
#         timestamp: str
#         open: float
#         high: float
#         low: float
#         close: float
#         volume: int = 1000
#         range_vs_atr: float = 0.8
#         rvol_slot_20: float = 1.0
#         vol_z: float = 0.0
#         delta_proxy: float = 0.0
#         delta_confidence: float = 50.0
#         flow_state: object = None
#
#     # Simulate session
#     candles = [
#         # Opening / IB
#         MockCandle("09:30", 100, 101.5, 99.5, 101, range_vs_atr=1.2),
#         MockCandle("09:45", 101, 102, 100.5, 101.5, range_vs_atr=0.9),
#         MockCandle("10:00", 101.5, 102.5, 101, 102, range_vs_atr=0.8),
#         MockCandle("10:15", 102, 102.3, 101.5, 101.8, range_vs_atr=0.5),
#         # IB complete, breakout
#         MockCandle("10:30", 101.8, 103, 101.5, 102.8, range_vs_atr=1.1, rvol_slot_20=1.5, delta_proxy=5000),
#         MockCandle("10:45", 102.8, 104, 102.5, 103.8, range_vs_atr=1.2, rvol_slot_20=1.6, delta_proxy=6000),
#         # Pullback
#         MockCandle("11:00", 103.8, 104, 103, 103.2, range_vs_atr=0.7),
#         MockCandle("11:15", 103.2, 103.5, 102.8, 103.3, range_vs_atr=0.5),
#         # Continuation with hammer
#         MockCandle("11:30", 103.3, 103.5, 102.5, 103.4, range_vs_atr=0.8),  # Hammer-ish
#         MockCandle("11:45", 103.4, 105, 103.2, 104.8, range_vs_atr=1.3, rvol_slot_20=1.8, delta_proxy=8000),
#     ]
#
#     # Create analyzer
#     analyzer = SessionAwareBarAnalyzer()
#
#     # Create session
#     ctx = analyzer.create_session(
#         session_date="2025-01-15",
#         prior_close=100.5,
#         daily_atr=3.0,
#         bar_timeframe_minutes=15
#     )
#
#     print("=" * 70)
#     print("SESSION-AWARE BAR ANALYSIS")
#     print("=" * 70)
#
#     # Analyze each bar
#     for i in range(4, len(candles)):  # Start from bar 4 (after IB)
#         analysis_candles = candles[:i+1]
#
#         result = analyzer.analyze(
#             candles=analysis_candles,
#             ema=101.5 + i * 0.2,
#             atr=0.8,
#             vwap=101.5 + i * 0.3,
#             support_levels=[101.5, 102.5],
#             resistance_levels=[104.0, 105.0],
#             prior_day_close=100.5,
#             daily_atr=3.0
#         )
#
#         c = candles[i]
#         print(f"\nBar {i} ({c.timestamp}): {c.open:.1f} -> {c.close:.1f}")
#         print(f"  {result}")
#         print(f"  {result.to_one_liner()}")
#
#     # Full log for last bar
#     print("\n" + "=" * 70)
#     print("DETAILED LOG FOR LAST BAR")
#     print("=" * 70)
#
#     notes: List[str] = []
#     result.write_to(notes)
#     for line in notes:
#         print(line)
#
#     # JSON output
#     print("\n" + "=" * 70)
#     print("JSON LOG")
#     print("=" * 70)
#
#     import json
#     print(json.dumps(result.to_log_dict(), indent=2))
