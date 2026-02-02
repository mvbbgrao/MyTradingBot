"""
Pattern Analyzer Module

Handles all candlestick pattern detection, analysis, and scoring.

Includes:
- Single-bar patterns (Hammer, Shooting Star, Doji, Marubozu, Pin Bars)
- Two-bar patterns (Engulfing, Two-Bar Momentum, Inside Bar)
- Three-bar patterns (Morning Star, Evening Star, Three Soldiers/Crows)
- ZigZag patterns (Z-Top, Z-Bottom)
- Pattern confidence and scoring
- Pattern-order flow alignment checks

Usage:
    from trading.pattern_analyzer import PatternAnalyzer
    from trading.order_flow_models import OFConfig

    analyzer = PatternAnalyzer(OFConfig.for_5min())
    context = analyzer.analyze_candlestick_context(candles)
    score = analyzer.score_pattern(context)
"""

from __future__ import annotations

from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass

from services.candle_models import Candle, ZigZagSignalType
from trading.order_flow_models import (
    OFConfig, CandlestickContext, CandlePattern, PatternType,
    OrderFlowDirection, BaseFlowAnalysisResult
)


# =============================================================================
# CANDLESTICK PATTERN IDENTIFIER
# =============================================================================

class CandlestickPatternIdentifier:
    """
    Identifies candlestick patterns from raw candle data.

    Supports:
    - Single-bar patterns (1 candle)
    - Two-bar patterns (2 candles)
    - Multi-bar patterns (3+ candles)
    """

    # ==================== THRESHOLDS ====================
    # These can be tuned per symbol/timeframe

    DOJI_BODY_MAX = 0.10  # Max body ratio for doji
    MARU_BODY_MIN = 0.85  # Min body ratio for marubozu
    MARU_WICK_MAX_FRAC = 0.08  # Max wick fraction for marubozu
    HAMMER_WICK_MULT = 2.0  # Lower wick must be 2x body
    HAMMER_UPPER_MAX_FRAC = 0.30  # Upper wick max fraction of body
    STAR_WICK_MULT = 2.0  # Upper wick must be 2x body
    STAR_LOWER_MAX_FRAC = 0.30  # Lower wick max fraction of body
    PIN_WICK_MULT = 3.0  # Wick must be 3x body
    PIN_DOM_MULT = 2.0  # Dominant wick must be 2x other
    STRONG_BODY_MIN = 0.60  # Strong body for momentum/engulfing
    CONFIRM_BODY_MIN = 0.45  # Confirm bar body min for engulfing cont

    @classmethod
    def identify_single_pattern(cls, candle: Candle,
                                prev_candle: Optional[Candle] = None
                                ) -> Tuple[PatternType, CandlePattern]:
        """
        Identify single and two-bar candlestick patterns.

        Args:
            candle: Current candle to analyze
            prev_candle: Previous candle (optional, needed for two-bar patterns)

        Returns:
            Tuple of (PatternType, CandlePattern strength)
        """
        if not candle:
            return PatternType.NONE, CandlePattern.NEUTRAL

        o, h, l, c = candle.open, candle.high, candle.low, candle.close
        vwap = getattr(candle, 'vwap', None) or c  # Fallback to close if no vwap

        body = abs(c - o)
        range_size = h - l

        if range_size == 0:
            return PatternType.NONE, CandlePattern.NEUTRAL

        body_ratio = body / range_size
        upper_wick = h - max(o, c)
        lower_wick = min(o, c) - l
        eps = 1e-8

        # ==================== TWO-BAR PATTERNS FIRST ====================
        if prev_candle is not None:
            po, ph, pl, pc = prev_candle.open, prev_candle.high, prev_candle.low, prev_candle.close
            prev_rng = max(ph - pl, eps)
            prev_body = abs(pc - po)
            prev_body_ratio = prev_body / prev_rng

            is_bull_prev = pc > po
            is_bear_prev = pc < po
            is_bull_cur = c > o
            is_bear_cur = c < o

            # 1) BULLISH_TWO_BAR_MOMENTUM:
            #    Two consecutive strong bull bodies; 2nd closes above 1st high
            if (is_bull_prev and is_bull_cur
                    and prev_body_ratio >= cls.STRONG_BODY_MIN
                    and body_ratio >= cls.STRONG_BODY_MIN
                    and c > ph - eps
                    and c > vwap - eps
                    and (c - vwap) >= 0.1 * body):
                return PatternType.BULLISH_TWO_BAR_MOMENTUM, CandlePattern.STRONG_BULLISH

            # 2) BEARISH_TWO_BAR_MOMENTUM: two strong bears; 2nd closes below 1st low
            if (is_bear_prev and is_bear_cur
                    and prev_body_ratio >= cls.STRONG_BODY_MIN
                    and body_ratio >= cls.STRONG_BODY_MIN
                    and c < pl + eps
                    and c < vwap + eps):
                return PatternType.BEARISH_TWO_BAR_MOMENTUM, CandlePattern.STRONG_BEARISH

            # 3) BULLISH_ENGULFING_CONT:
            #    Prev red; current bull with strong body; current body engulfs prev body;
            #    current closes above prev high (continuation context)
            engulf_body = (o <= pc + eps) and (c >= po - eps)
            if (is_bear_prev and is_bull_cur
                    and body_ratio >= cls.CONFIRM_BODY_MIN
                    and engulf_body
                    and c > ph - eps
                    and c > vwap - eps
                    and (c - vwap) >= 0.1 * body):
                return PatternType.BULLISH_ENGULFING_CONT, CandlePattern.STRONG_BULLISH

            # 4) BEARISH_ENGULFING_CONT: prev green; current strong bear; body engulfs; close below prev low
            bearish_engulf_body = (o >= pc - eps) and (c <= po + eps)
            if (is_bull_prev and is_bear_cur
                    and body_ratio >= cls.CONFIRM_BODY_MIN
                    and bearish_engulf_body
                    and c < pl + eps
                    and c < vwap + eps):
                return PatternType.BEARISH_ENGULFING_CONT, CandlePattern.STRONG_BEARISH

        # ==================== SINGLE-BAR PATTERNS ====================

        # Doji - very small body
        if body_ratio < cls.DOJI_BODY_MAX:
            return PatternType.DOJI, CandlePattern.NEUTRAL

        # Hammer - small body at top, long lower wick
        if (lower_wick > body * cls.HAMMER_WICK_MULT
                and upper_wick < body * cls.HAMMER_UPPER_MAX_FRAC
                and body_ratio < 0.4):
            return PatternType.HAMMER, CandlePattern.BULLISH

        # Shooting Star - small body at bottom, long upper wick
        if (upper_wick > body * cls.STAR_WICK_MULT
                and lower_wick < body * cls.STAR_LOWER_MAX_FRAC
                and body_ratio < 0.4):
            return PatternType.SHOOTING_STAR, CandlePattern.BEARISH

        # Pin Bars - extreme wicks
        if upper_wick > body * cls.PIN_WICK_MULT and upper_wick > lower_wick * cls.PIN_DOM_MULT:
            return PatternType.PIN_BAR_BEAR, CandlePattern.BEARISH
        if lower_wick > body * cls.PIN_WICK_MULT and lower_wick > upper_wick * cls.PIN_DOM_MULT:
            return PatternType.PIN_BAR_BULL, CandlePattern.BULLISH

        # Marubozu - strong body, minimal wicks
        if body_ratio > cls.MARU_BODY_MIN:
            if c > o:
                return PatternType.MARUBOZU_BULL, CandlePattern.STRONG_BULLISH
            else:
                return PatternType.MARUBOZU_BEAR, CandlePattern.STRONG_BEARISH

        # ==================== CLASSIC TWO-BAR PATTERNS ====================
        if prev_candle is not None:
            prev_o, prev_c = prev_candle.open, prev_candle.close

            # Bullish Engulfing
            if prev_c < prev_o and c > o:
                if o <= prev_c and c >= prev_o and body > abs(prev_c - prev_o):
                    return PatternType.BULLISH_ENGULFING, CandlePattern.STRONG_BULLISH

            # Bearish Engulfing
            if prev_c > prev_o and c < o:
                if o >= prev_c and c <= prev_o and body > abs(prev_c - prev_o):
                    return PatternType.BEARISH_ENGULFING, CandlePattern.STRONG_BEARISH

            # Inside Bar
            if h <= prev_candle.high and l >= prev_candle.low:
                return PatternType.INSIDE_BAR, CandlePattern.NEUTRAL

        # ==================== DEFAULT ====================
        if c > o:
            return PatternType.NONE, CandlePattern.BULLISH
        elif c < o:
            return PatternType.NONE, CandlePattern.BEARISH
        else:
            return PatternType.NONE, CandlePattern.NEUTRAL

    @classmethod
    def identify_multi_pattern(cls, candles: List[Candle]) -> Tuple[PatternType, CandlePattern]:
        """
        Identify three-bar patterns.

        Args:
            candles: List of candles (uses last 3-5)

        Returns:
            Tuple of (PatternType, CandlePattern strength)
        """
        if len(candles) < 3:
            return PatternType.NONE, CandlePattern.NEUTRAL

        # Get last 3 candles
        c1, c2, c3 = candles[-3], candles[-2], candles[-1]

        # Three White Soldiers
        if (c1.close > c1.open and c2.close > c2.open and c3.close > c3.open and
                c2.close > c1.close and c3.close > c2.close and
                c2.open > c1.open and c3.open > c2.open):
            return PatternType.THREE_WHITE_SOLDIERS, CandlePattern.STRONG_BULLISH

        # Three Black Crows
        if (c1.close < c1.open and c2.close < c2.open and c3.close < c3.open and
                c2.close < c1.close and c3.close < c2.close and
                c2.open < c1.open and c3.open < c2.open):
            return PatternType.THREE_BLACK_CROWS, CandlePattern.STRONG_BEARISH

        # Morning Star (bullish reversal)
        if (c1.close < c1.open and
                abs(c2.close - c2.open) < (c2.high - c2.low) * 0.3 and
                c3.close > c3.open and
                c3.close > (c1.open + c1.close) / 2):
            return PatternType.MORNING_STAR, CandlePattern.STRONG_BULLISH

        # Evening Star (bearish reversal)
        if (c1.close > c1.open and
                abs(c2.close - c2.open) < (c2.high - c2.low) * 0.3 and
                c3.close < c3.open and
                c3.close < (c1.open + c1.close) / 2):
            return PatternType.EVENING_STAR, CandlePattern.STRONG_BEARISH

        # ZigZag patterns (require zSignal attribute)
        if hasattr(c3, 'zSignal') and c3.zSignal is not None:
            if (c3.close > c3.open
                    and c3.zSignal.signal_type == ZigZagSignalType.BOTTOM
                    and getattr(c3, 'is_z_bull_bar', False)):
                return PatternType.Z_BOTTOM, CandlePattern.STRONG_BULLISH

            if (c3.close < c3.open
                    and c3.zSignal.signal_type == ZigZagSignalType.TOP
                    and getattr(c3, 'is_z_bear_bar', False)):
                return PatternType.Z_TOP, CandlePattern.STRONG_BEARISH

        return PatternType.NONE, CandlePattern.NEUTRAL


# =============================================================================
# PATTERN ANALYZER
# =============================================================================

class PatternAnalyzer:
    """
    Analyzes candlestick patterns and provides scoring and context.

    This class handles:
    - Pattern identification via CandlestickPatternIdentifier
    - Pattern confidence calculation
    - Pattern scoring for trade decisions
    - Pattern-order flow alignment checking
    - Entry/stop/target strategy generation

    Attributes:
        cfg: Configuration object
        pattern_identifier: CandlestickPatternIdentifier instance
    """

    # Strong patterns that get bonus confidence
    STRONG_PATTERNS = [
        PatternType.BULLISH_ENGULFING, PatternType.BEARISH_ENGULFING,
        PatternType.MORNING_STAR, PatternType.EVENING_STAR,
        PatternType.THREE_WHITE_SOLDIERS, PatternType.THREE_BLACK_CROWS,
        PatternType.BULLISH_TWO_BAR_MOMENTUM, PatternType.BEARISH_TWO_BAR_MOMENTUM,
        PatternType.BULLISH_ENGULFING_CONT, PatternType.BEARISH_ENGULFING_CONT,
        PatternType.Z_BOTTOM, PatternType.Z_TOP,
    ]

    def __init__(self, cfg: OFConfig = None):
        """
        Initialize the pattern analyzer.

        Args:
            cfg: Configuration object. Defaults to OFConfig() if not provided.
        """
        self.cfg = cfg or OFConfig()
        self.pattern_identifier = CandlestickPatternIdentifier()

        # Pattern-specific settings
        self.volume_confirmation_mult = getattr(cfg, 'volume_confirmation_mult', 1.2)
        self.key_level_lookback = getattr(cfg, 'key_level_lookback', 20)

    # ==========================================================================
    # SUPPORT METHODS
    # ==========================================================================

    def _calculate_simple_atr(self, candles: List[Candle], period: int = 10) -> float:
        """Calculate simple Average True Range."""
        if len(candles) < 2:
            return 0.0
        true_ranges: List[float] = []
        start = max(1, len(candles) - period)
        for i in range(start, len(candles)):
            h = candles[i].high
            l = candles[i].low
            pc = candles[i - 1].close
            tr = max(h - l, abs(h - pc), abs(l - pc))
            true_ranges.append(tr)
        return (sum(true_ranges) / len(true_ranges)) if true_ranges else 0.0

    def _is_at_support(self, candles: List[Candle]) -> bool:
        """Check if current price is at support level."""
        candles_needed = 6 if candles[-1].timeframe == 15 else 8
        if len(candles) < candles_needed:
            return False
        last = candles[-1]
        recent_lows = [c.low for c in candles[-candles_needed:-1]]
        support = min(recent_lows)
        atr = getattr(last, 'atr', None) or self._calculate_simple_atr(candles)
        return bool(atr) and abs(last.low - support) < atr * 0.5

    def _is_at_resistance(self, candles: List[Candle]) -> bool:
        """Check if current price is at resistance level."""
        candles_needed = 6 if candles[-1].timeframe == 15 else 8
        if len(candles) < candles_needed:
            return False
        last = candles[-1]
        recent_highs = [c.high for c in candles[-candles_needed:-1]]
        resistance = max(recent_highs)
        atr = getattr(last, 'atr', None) or self._calculate_simple_atr(candles)
        return bool(atr) and abs(last.high - resistance) < atr * 0.5

    def _check_key_level(self, candles: List[Candle]) -> bool:
        """Check if current candle is at a key support/resistance level."""
        return self._is_at_support(candles) or self._is_at_resistance(candles)

    def _calculate_volume_ratio(self, current: Candle, candles: List[Candle]) -> float:
        """
        Calculate volume ratio relative to recent average.

        Uses vol_z_session if available, otherwise estimates from raw volume.
        """
        # Prefer session z-score when available
        vz = getattr(current, 'vol_z_session', None)
        if vz is None:
            vz = getattr(current, 'vol_z', None) or 0.0
        # Convert z-score to rough multiplicative ratio: 1 + 0.5*|z|
        return 1.0 + 0.5 * abs(vz or 0.0)

    def _has_volume_confirmation(self, current: Candle) -> bool:
        """Check if current candle has volume confirmation (>1 std dev above mean)."""
        vz = getattr(current, 'vol_z_session', None)
        if vz is None:
            vz = getattr(current, 'vol_z', None) or 0.0
        return abs(vz or 0.0) >= 1.0

    # ==========================================================================
    # PATTERN CONFIDENCE
    # ==========================================================================

    def _calculate_pattern_confidence(self, pattern_type: PatternType,
                                      pattern_strength: CandlePattern,
                                      with_volume: bool,
                                      at_key_level: bool) -> float:
        """
        Calculate confidence score for a pattern.

        Args:
            pattern_type: The identified pattern type
            pattern_strength: The pattern's directional strength
            with_volume: Whether volume confirms the pattern
            at_key_level: Whether pattern occurs at support/resistance

        Returns:
            Confidence score between 0 and 100
        """
        confidence = 50.0  # Base confidence

        # Pattern strength contribution
        if pattern_strength in (CandlePattern.STRONG_BULLISH, CandlePattern.STRONG_BEARISH):
            confidence += 20
        elif pattern_strength in (CandlePattern.BULLISH, CandlePattern.BEARISH):
            confidence += 10

        # Strong pattern bonus
        if pattern_type in self.STRONG_PATTERNS:
            confidence += 15

        # Context bonuses
        if with_volume:
            confidence += 10
        if at_key_level:
            confidence += 5

        return min(100, confidence)

    def _generate_pattern_description(self, pattern_type: PatternType,
                                      pattern_strength: CandlePattern,
                                      with_volume: bool,
                                      at_key_level: bool) -> str:
        """Generate descriptive text for a pattern."""
        desc = f"{pattern_type.value} ({pattern_strength.name})"

        modifiers = []
        if with_volume:
            modifiers.append("Volume Confirmed")
        if at_key_level:
            modifiers.append("At Key Level")

        if modifiers:
            desc += " - " + ", ".join(modifiers)

        return desc

    # ==========================================================================
    # MAIN ANALYSIS METHOD
    # ==========================================================================

    def analyze_candlestick_context(self, candles: List[Candle]) -> CandlestickContext:
        """
        Analyze candlestick patterns and return full context.

        This is the main entry point for pattern analysis.

        Args:
            candles: List of candles (needs at least 2, ideally 5+)

        Returns:
            CandlestickContext with pattern info, confidence, and context flags
        """
        if len(candles) < 2:
            return CandlestickContext(
                pattern_type=PatternType.NONE,
                pattern_strength=CandlePattern.NEUTRAL,
                pattern_name="none",
                at_key_level=False,
                with_volume=False,
                volume_ratio=1.0,
                pattern_description="Insufficient data",
                confidence_score=0.0
            )

        current = candles[-1]
        prev = candles[-2] if len(candles) > 1 else None

        # Identify single-bar pattern (includes two-bar with prev)
        pattern_type, pattern_strength = self.pattern_identifier.identify_single_pattern(
            current, prev
        )

        # Check for multi-bar patterns (override single if found)
        if len(candles) >= 3:
            multi_pattern, multi_strength = self.pattern_identifier.identify_multi_pattern(
                candles[-5:] if len(candles) >= 5 else candles
            )
            if multi_pattern != PatternType.NONE:
                # Multi-patterns are generally stronger signals
                pattern_type = multi_pattern
                pattern_strength = multi_strength

        # Context checks
        at_key_level = self._check_key_level(candles)
        volume_ratio = self._calculate_volume_ratio(current, candles)
        with_volume = self._has_volume_confirmation(current)

        # Calculate confidence
        confidence_score = self._calculate_pattern_confidence(
            pattern_type, pattern_strength, with_volume, at_key_level
        )

        # Generate description
        description = self._generate_pattern_description(
            pattern_type, pattern_strength, with_volume, at_key_level
        )

        return CandlestickContext(
            pattern_type=pattern_type,
            pattern_strength=pattern_strength,
            pattern_name=pattern_type.value,
            at_key_level=at_key_level,
            with_volume=with_volume,
            volume_ratio=volume_ratio,
            pattern_description=description,
            confidence_score=confidence_score
        )

    # ==========================================================================
    # PATTERN SCORING
    # ==========================================================================

    def score_pattern(self, ctx: CandlestickContext) -> Dict[str, float]:
        """
        Score a pattern for long/short bias.

        Args:
            ctx: CandlestickContext from analyze_candlestick_context()

        Returns:
            Dict with 'long' and 'short' scores (0-100)
        """
        # Baselines per pattern strength
        if ctx.pattern_strength == CandlePattern.STRONG_BULLISH:
            base = (85, 15)
        elif ctx.pattern_strength == CandlePattern.BULLISH:
            base = (65, 25)
        elif ctx.pattern_strength == CandlePattern.STRONG_BEARISH:
            base = (15, 85)
        elif ctx.pattern_strength == CandlePattern.BEARISH:
            base = (25, 65)
        elif ctx.pattern_strength == CandlePattern.NEUTRAL:
            base = (40, 40)
        else:
            base = (30, 30)

        # Scale by confidence (pull toward neutral when low confidence)
        conf = max(0.0, min(1.0, ctx.confidence_score / 100.0))
        long_score = 40 + conf * (base[0] - 40)
        short_score = 40 + conf * (base[1] - 40)

        return {'long': long_score, 'short': short_score}

    # ==========================================================================
    # ALIGNMENT CHECKS
    # ==========================================================================

    def check_pattern_confluence(self, flow_direction: str,
                                 ctx: CandlestickContext) -> bool:
        """
        Check if pattern aligns with order flow direction.

        Args:
            flow_direction: 'bullish', 'bearish', or 'neutral' (from order flow)
            ctx: CandlestickContext

        Returns:
            True if pattern confirms flow direction
        """
        bullish = ctx.pattern_strength in (CandlePattern.BULLISH, CandlePattern.STRONG_BULLISH)
        bearish = ctx.pattern_strength in (CandlePattern.BEARISH, CandlePattern.STRONG_BEARISH)

        dirn = flow_direction.lower()
        if bullish and dirn == 'bullish':
            return True
        if bearish and dirn == 'bearish':
            return True
        return False

    def check_pattern_orderflow_alignment(self,
                                          analysis_result: BaseFlowAnalysisResult,
                                          ctx: CandlestickContext) -> bool:
        """
        Check if pattern aligns with full order flow analysis result.

        Uses momentum_score if available, otherwise falls back to direction.

        Args:
            analysis_result: BaseFlowAnalysisResult from order flow analysis
            ctx: CandlestickContext

        Returns:
            True if pattern confirms order flow
        """
        bullish = ctx.pattern_strength in (CandlePattern.BULLISH, CandlePattern.STRONG_BULLISH)
        bearish = ctx.pattern_strength in (CandlePattern.BEARISH, CandlePattern.STRONG_BEARISH)

        # Check momentum first (more reliable than direction string)
        ms = getattr(analysis_result, 'momentum_score', 0.0)
        if abs(ms) > 0.05:  # Ignore micro noise
            return (bullish and ms > 0) or (bearish and ms < 0)

        # Fall back to direction
        dirn = (getattr(analysis_result, 'direction', '') or '').lower()
        return (bullish and dirn == 'bullish') or (bearish and dirn == 'bearish')

    def enhance_strength_with_pattern(self, base_strength: str,
                                      ctx: CandlestickContext,
                                      pattern_alignment: bool) -> str:
        """
        Enhance signal strength based on pattern confluence.

        Args:
            base_strength: Current strength ('Weak', 'Moderate', 'Strong')
            ctx: CandlestickContext
            pattern_alignment: Whether pattern aligns with order flow

        Returns:
            Enhanced strength string
        """
        if pattern_alignment and ctx.confidence_score > 70:
            if base_strength == "Weak":
                return "Moderate"
            elif base_strength == "Moderate":
                return "Strong"
        return base_strength

    # ==========================================================================
    # TRADE CONFIDENCE
    # ==========================================================================

    def calculate_pattern_confidence_bonus(self,
                                           ctx: CandlestickContext,
                                           pattern_confluence: bool) -> float:
        """
        Calculate confidence bonus from pattern analysis.

        Args:
            ctx: CandlestickContext
            pattern_confluence: Whether pattern aligns with trade direction

        Returns:
            Confidence bonus (0-25)
        """
        bonus = 0.0

        if pattern_confluence:
            bonus += 10

        if ctx.with_volume:
            bonus += 5

        if ctx.at_key_level:
            bonus += 3

        if ctx.confidence_score > 80:
            bonus += 5

        return min(25, bonus)

    # ==========================================================================
    # STRATEGY GENERATION
    # ==========================================================================

    def generate_entry_strategy(self, direction: str,
                                candles: List[Candle],
                                ctx: CandlestickContext) -> str:
        """
        Generate entry strategy with pattern awareness.

        Args:
            direction: 'long', 'short', or 'neutral'
            candles: List of candles
            ctx: CandlestickContext

        Returns:
            Entry strategy string
        """
        if direction == "neutral":
            return "No entry – wait for clearer signal or confirmation"

        last = candles[-1]

        # Pattern-specific entry strategies
        if ctx.pattern_type == PatternType.HAMMER and direction == "long":
            return f"Enter long above hammer high at {last.high:.2f}"
        elif ctx.pattern_type == PatternType.SHOOTING_STAR and direction == "short":
            return f"Enter short below shooting star low at {last.low:.2f}"
        elif ctx.pattern_type in [PatternType.BULLISH_ENGULFING, PatternType.MORNING_STAR,
                                  PatternType.BULLISH_TWO_BAR_MOMENTUM, PatternType.BULLISH_ENGULFING_CONT]:
            return f"Enter long at {last.close:.2f} - Bullish reversal/momentum pattern"
        elif ctx.pattern_type in [PatternType.BEARISH_ENGULFING, PatternType.EVENING_STAR,
                                  PatternType.BEARISH_TWO_BAR_MOMENTUM, PatternType.BEARISH_ENGULFING_CONT]:
            return f"Enter short at {last.close:.2f} - Bearish reversal/momentum pattern"
        elif ctx.pattern_type == PatternType.Z_BOTTOM and direction == "long":
            return f"Enter long at {last.close:.2f} - ZigZag bottom confirmed"
        elif ctx.pattern_type == PatternType.Z_TOP and direction == "short":
            return f"Enter short at {last.close:.2f} - ZigZag top confirmed"

        # Default entry
        return f"Enter {direction} at {last.close:.2f}"

    def generate_stop_strategy(self, direction: str,
                               candles: List[Candle],
                               ctx: CandlestickContext) -> Tuple[str, float]:
        """
        Generate stop strategy with pattern awareness.

        Args:
            direction: 'long', 'short', or 'neutral'
            candles: List of candles
            ctx: CandlestickContext

        Returns:
            Tuple of (stop strategy string, stop price)
        """
        if direction == "neutral":
            return "N/A", 0.0

        last = candles[-1]
        atr = self._calculate_simple_atr(candles)

        # Pattern-specific stops
        if ctx.pattern_type == PatternType.HAMMER and direction == "long":
            stop = last.low - 0.1 * atr
            return f"Stop below hammer low at {stop:.2f}", stop
        elif ctx.pattern_type == PatternType.SHOOTING_STAR and direction == "short":
            stop = last.high + 0.1 * atr
            return f"Stop above shooting star high at {stop:.2f}", stop
        elif ctx.pattern_type in [PatternType.BULLISH_ENGULFING, PatternType.MORNING_STAR,
                                  PatternType.Z_BOTTOM] and direction == "long":
            stop = min(last.low, candles[-2].low) - 0.1 * atr
            return f"Stop below pattern low at {stop:.2f}", stop
        elif ctx.pattern_type in [PatternType.BEARISH_ENGULFING, PatternType.EVENING_STAR,
                                  PatternType.Z_TOP] and direction == "short":
            stop = max(last.high, candles[-2].high) + 0.1 * atr
            return f"Stop above pattern high at {stop:.2f}", stop

        # Default ATR-based stop
        if direction == "long":
            stop = last.close - 1.5 * atr
            return f"Stop at {stop:.2f} (1.5 ATR)", stop
        else:
            stop = last.close + 1.5 * atr
            return f"Stop at {stop:.2f} (1.5 ATR)", stop

    def generate_target_strategy(self, direction: str,
                                 candles: List[Candle],
                                 ctx: CandlestickContext) -> Tuple[str, float]:
        """
        Generate target strategy with pattern awareness.

        Args:
            direction: 'long', 'short', or 'neutral'
            candles: List of candles
            ctx: CandlestickContext

        Returns:
            Tuple of (target strategy string, T1 price)
        """
        if direction == "neutral":
            return "N/A", 0.0

        last = candles[-1]
        atr = self._calculate_simple_atr(candles)

        # Adjust targets based on pattern strength
        if ctx.pattern_strength in [CandlePattern.STRONG_BULLISH, CandlePattern.STRONG_BEARISH]:
            mult1, mult2 = 2.5, 4.0
        else:
            mult1, mult2 = 2.0, 3.0

        if direction == "long":
            target1 = last.close + atr * mult1
            target2 = last.close + atr * mult2
            return f"T1: {target1:.2f} ({mult1:.1f}x ATR), T2: {target2:.2f} ({mult2:.1f}x ATR)", target1
        else:
            target1 = last.close - atr * mult1
            target2 = last.close - atr * mult2
            return f"T1: {target1:.2f} ({mult1:.1f}x ATR), T2: {target2:.2f} ({mult2:.1f}x ATR)", target1

    # ==========================================================================
    # POSITION SIZING
    # ==========================================================================

    def determine_pattern_size_factor(self, ctx: CandlestickContext) -> float:
        """
        Get position size multiplier based on pattern quality.

        Args:
            ctx: CandlestickContext

        Returns:
            Multiplier (0.5 to 1.0)
        """
        if ctx.confidence_score > 80 and ctx.with_volume:
            return 1.0
        elif ctx.confidence_score > 70:
            return 0.9
        elif ctx.confidence_score > 60:
            return 0.8
        elif ctx.confidence_score > 50:
            return 0.7
        else:
            return 0.5

    # ==========================================================================
    # UTILITY
    # ==========================================================================

    def get_pattern_bias(self, ctx: CandlestickContext) -> str:
        """
        Get simple directional bias from pattern.

        Returns:
            'long', 'short', or 'neutral'
        """
        if ctx.pattern_strength in (CandlePattern.STRONG_BULLISH, CandlePattern.BULLISH):
            return 'long'
        elif ctx.pattern_strength in (CandlePattern.STRONG_BEARISH, CandlePattern.BEARISH):
            return 'short'
        else:
            return 'neutral'


# =============================================================================
# BACKWARD COMPATIBILITY ALIAS
# =============================================================================

# Alias for existing code that uses SimplifiedCandlestickAnalyzer
SimplifiedCandlestickAnalyzer = CandlestickPatternIdentifier