import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Optional, Dict, List, Tuple
from enum import Enum
from dataclasses import dataclass, field
from services.candle_models import Candle
import logging
import pytz

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


# Enums remain the same
class RelativeStrengthSignal(Enum):
    """Comprehensive relative strength signals"""
    BEST = 3
    BETTER = 2
    GOOD = 1
    NEUTRAL = 0
    POOR = -1
    BAD = -2
    WORST = -3


class TrendAlignment(Enum):
    """SuperTrend alignment between asset and market"""
    BULLISH_DIVERGENCE = 2
    BOTH_BULLISH = 1
    MIXED = 0
    BOTH_BEARISH = -1
    BEARISH_DIVERGENCE = -2


class CandlePattern(Enum):
    """Individual candlestick patterns"""
    STRONG_BULLISH = 2
    BULLISH = 1
    NEUTRAL = 0
    BEARISH = -1
    STRONG_BEARISH = -2


class PatternType(Enum):
    """Specific pattern identification"""
    BULLISH_ENGULFING = "Bullish Engulfing"
    BEARISH_ENGULFING = "Bearish Engulfing"
    HAMMER = "Hammer"
    SHOOTING_STAR = "Shooting Star"
    DOJI = "Doji"
    MARUBOZU_BULL = "Bullish Marubozu"
    MARUBOZU_BEAR = "Bearish Marubozu"
    MORNING_STAR = "Morning Star"
    EVENING_STAR = "Evening Star"
    PIN_BAR_BULL = "Bullish Pin Bar"
    PIN_BAR_BEAR = "Bearish Pin Bar"
    INSIDE_BAR = "Inside Bar"
    THREE_WHITE_SOLDIERS = "Three White Soldiers"
    THREE_BLACK_CROWS = "Three Black Crows"
    NONE = "None"


# Dataclasses remain mostly the same
@dataclass
class CandlestickAnalysis:
    """Candlestick pattern analysis component"""
    asset_pattern: PatternType
    asset_pattern_strength: CandlePattern
    spy_pattern: PatternType
    spy_pattern_strength: CandlePattern
    pattern_divergence: float
    at_key_level: bool
    with_volume: bool
    interpretation: str
    score: float


@dataclass
class VWAPAnalysis:
    """VWAP-based analysis component"""
    asset_vwap: float
    asset_distance_pct: float
    asset_position: str
    spy_vwap: float
    spy_distance_pct: float
    spy_position: str
    relative_distance: float
    score: float


@dataclass
class SuperTrendAnalysis:
    """SuperTrend analysis component"""
    asset_st: float
    asset_direction: int
    asset_distance_pct: float
    spy_st: float
    spy_direction: int
    spy_distance_pct: float
    alignment: TrendAlignment
    relative_distance: float
    score: float


@dataclass
class MomentumAnalysis:
    """Price momentum analysis component"""
    asset_return_5bar: float
    asset_return_20bar: float
    spy_return_5bar: float
    spy_return_20bar: float
    relative_momentum_short: float
    relative_momentum_long: float
    momentum_acceleration: float
    score: float


@dataclass
class VolumeAnalysis:
    """Volume analysis component"""
    asset_volume_ratio: float
    spy_volume_ratio: float
    relative_volume: float
    asset_obv_trend: str
    volume_price_correlation: float
    score: float


@dataclass
class ComprehensiveRSSnapshot:
    """Complete V4 snapshot with candlestick patterns"""
    timestamp: datetime
    ticker: str
    asset_ohlc: Dict
    spy_ohlc: Dict
    vwap_analysis: VWAPAnalysis
    supertrend_analysis: SuperTrendAnalysis
    momentum_analysis: MomentumAnalysis
    volume_analysis: VolumeAnalysis
    candlestick_analysis: CandlestickAnalysis
    composite_score: float
    signal: RelativeStrengthSignal
    confidence: float
    interpretation: str


class CandlestickPatternAnalyzer:
    """Analyzes candlestick patterns for relative strength using Candle objects"""

    @staticmethod
    def identify_single_pattern(candle, prev_candle=None, support_level=None, resistance_level=None) -> Tuple[
        PatternType, CandlePattern]:
        """
        Identify single and two-bar candlestick patterns using Candle objects
        """
        o, h, l, c = candle.open, candle.high, candle.low, candle.close
        body = abs(c - o)
        range_size = h - l

        if range_size == 0:
            return PatternType.NONE, CandlePattern.NEUTRAL

        body_ratio = body / range_size
        upper_wick = h - max(o, c)
        lower_wick = min(o, c) - l

        # Doji - very small body
        if body_ratio < 0.1:
            return PatternType.DOJI, CandlePattern.NEUTRAL

        # Hammer - small body at top, long lower wick
        if lower_wick > body * 2 and upper_wick < body * 0.3:
            if support_level and abs(l - support_level) / support_level < 0.01:
                return PatternType.HAMMER, CandlePattern.STRONG_BULLISH
            return PatternType.HAMMER, CandlePattern.BULLISH

        # Shooting Star - small body at bottom, long upper wick
        if upper_wick > body * 2 and lower_wick < body * 0.3:
            if resistance_level and abs(h - resistance_level) / resistance_level < 0.01:
                return PatternType.SHOOTING_STAR, CandlePattern.STRONG_BEARISH
            return PatternType.SHOOTING_STAR, CandlePattern.BEARISH

        # Pin Bars - extreme wicks
        if upper_wick > body * 3 and upper_wick > lower_wick * 2:
            return PatternType.PIN_BAR_BEAR, CandlePattern.BEARISH
        if lower_wick > body * 3 and lower_wick > upper_wick * 2:
            return PatternType.PIN_BAR_BULL, CandlePattern.BULLISH

        # Marubozu - strong body, minimal wicks
        if body_ratio > 0.85:
            if c > o:
                return PatternType.MARUBOZU_BULL, CandlePattern.BULLISH
            else:
                return PatternType.MARUBOZU_BEAR, CandlePattern.BEARISH

        # Engulfing patterns (needs previous candle)
        if prev_candle is not None:
            prev_o, prev_c = prev_candle.open, prev_candle.close

            # Bullish Engulfing
            if prev_c < prev_o and c > o:
                if o < prev_c and c > prev_o:
                    return PatternType.BULLISH_ENGULFING, CandlePattern.STRONG_BULLISH

            # Bearish Engulfing
            if prev_c > prev_o and c < o:
                if o > prev_c and c < prev_o:
                    return PatternType.BEARISH_ENGULFING, CandlePattern.STRONG_BEARISH

            # Inside Bar
            if h <= prev_candle.high and l >= prev_candle.low:
                return PatternType.INSIDE_BAR, CandlePattern.NEUTRAL

        # Default based on direction
        if c > o:
            return PatternType.NONE, CandlePattern.BULLISH
        elif c < o:
            return PatternType.NONE, CandlePattern.BEARISH
        else:
            return PatternType.NONE, CandlePattern.NEUTRAL

    @staticmethod
    def identify_multi_pattern(candles: List) -> Tuple[PatternType, CandlePattern]:
        """
        Identify three-bar patterns using list of Candle objects
        """
        if len(candles) < 3:
            return PatternType.NONE, CandlePattern.NEUTRAL

        # Get last 3 candles
        c1, c2, c3 = candles[-3], candles[-2], candles[-1]

        # Three White Soldiers
        if (c1.close > c1.open and c2.close > c2.open and c3.close > c3.open and
                c2.close > c1.close and c3.close > c2.close):
            return PatternType.THREE_WHITE_SOLDIERS, CandlePattern.STRONG_BULLISH

        # Three Black Crows
        if (c1.close < c1.open and c2.close < c2.open and c3.close < c3.open and
                c2.close < c1.close and c3.close < c2.close):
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

        return PatternType.NONE, CandlePattern.NEUTRAL


class MarketCorrelationAnalyzer:
    """
    Version 4: Modified to work with Candle class objects
    """

    def __init__(self, momentum_periods: List[int] = None,
                 volume_lookback: int = 20,
                 component_weights: Dict = None):
        """
        Initialize V4 simulator for Candle objects
        """
        self.momentum_periods = momentum_periods or [5, 20]
        self.volume_lookback = volume_lookback

        # Component weights for V4
        self.weights = component_weights or {
            'vwap': 0.20,
            'supertrend': 0.25,
            'momentum': 0.20,
            'volume': 0.20,
            'candlestick': 0.15
        }

        self.pattern_analyzer = CandlestickPatternAnalyzer()

    def analyze_vwap_component(self, asset_candle, spy_candle) -> VWAPAnalysis:
        """Analyze VWAP component using Candle objects"""
        if not asset_candle.vwap or not spy_candle.vwap:
            return VWAPAnalysis(
                asset_vwap=asset_candle.close, asset_distance_pct=0, asset_position="At",
                spy_vwap=spy_candle.close, spy_distance_pct=0, spy_position="At",
                relative_distance=0, score=0
            )

        asset_distance = ((asset_candle.close - asset_candle.vwap) / asset_candle.vwap) * 100
        spy_distance = ((spy_candle.close - spy_candle.vwap) / spy_candle.vwap) * 100

        asset_pos = "Above" if asset_distance > 0 else "Below" if asset_distance < -0.2 else "At"
        spy_pos = "Above" if spy_distance > 0 else "Below" if spy_distance < -0.2 else "At"

        relative = asset_distance - spy_distance

        if asset_distance > 0 and spy_distance < 0:
            score = min(1.0, (asset_distance - spy_distance) / 5)
        elif asset_distance < 0 and spy_distance > 0:
            score = max(-1.0, (asset_distance - spy_distance) / 5)
        else:
            score = np.tanh(relative / 3)

        return VWAPAnalysis(
            asset_vwap=asset_candle.vwap,
            asset_distance_pct=asset_distance,
            asset_position=asset_pos,
            spy_vwap=spy_candle.vwap,
            spy_distance_pct=spy_distance,
            spy_position=spy_pos,
            relative_distance=relative,
            score=score
        )

    def analyze_supertrend_component(self, asset_candle, spy_candle) -> SuperTrendAnalysis:
        """Analyze SuperTrend component using Candle objects"""
        if not asset_candle.tsl or not spy_candle.tsl:
            return SuperTrendAnalysis(
                asset_st=asset_candle.close, asset_direction=0, asset_distance_pct=0,
                spy_st=spy_candle.close, spy_direction=0, spy_distance_pct=0,
                alignment=TrendAlignment.MIXED, relative_distance=0, score=0
            )

        asset_distance = ((asset_candle.close - asset_candle.tsl) / asset_candle.tsl) * 100
        spy_distance = ((spy_candle.close - spy_candle.tsl) / spy_candle.tsl) * 100

        if asset_candle.supertrend > 0 and spy_candle.supertrend < 0:
            alignment = TrendAlignment.BULLISH_DIVERGENCE
            score = 1.0
        elif asset_candle.supertrend < 0 and spy_candle.supertrend > 0:
            alignment = TrendAlignment.BEARISH_DIVERGENCE
            score = -1.0
        elif asset_candle.supertrend > 0 and spy_candle.supertrend > 0:
            alignment = TrendAlignment.BOTH_BULLISH
            score = np.tanh((asset_distance - spy_distance) / 3) * 0.5
        elif asset_candle.supertrend < 0 and spy_candle.supertrend < 0:
            alignment = TrendAlignment.BOTH_BEARISH
            score = np.tanh((asset_distance - spy_distance) / 3) * 0.5
        else:
            alignment = TrendAlignment.MIXED
            score = 0

        return SuperTrendAnalysis(
            asset_st=asset_candle.tsl,
            asset_direction=asset_candle.supertrend,
            asset_distance_pct=asset_distance,
            spy_st=spy_candle.tsl,
            spy_direction=spy_candle.supertrend,
            spy_distance_pct=spy_distance,
            alignment=alignment,
            relative_distance=asset_distance - spy_distance,
            score=score
        )

    def analyze_momentum_component(self, asset_candles: List, spy_candles: List) -> MomentumAnalysis:
        """Analyze momentum using lists of Candle objects"""
        min_required = max(self.momentum_periods)

        if len(asset_candles) < min_required or len(spy_candles) < min_required:
            if len(asset_candles) >= 2 and len(spy_candles) >= 2:
                asset_ret_short = ((asset_candles[-1].close / asset_candles[0].close - 1) * 100)
                spy_ret_short = ((spy_candles[-1].close / spy_candles[0].close - 1) * 100)

                return MomentumAnalysis(
                    asset_return_5bar=asset_ret_short,
                    asset_return_20bar=0,
                    spy_return_5bar=spy_ret_short,
                    spy_return_20bar=0,
                    relative_momentum_short=asset_ret_short - spy_ret_short,
                    relative_momentum_long=0,
                    momentum_acceleration=0,
                    score=np.tanh((asset_ret_short - spy_ret_short) / 5) * 0.5
                )
            else:
                return MomentumAnalysis(
                    asset_return_5bar=0, asset_return_20bar=0,
                    spy_return_5bar=0, spy_return_20bar=0,
                    relative_momentum_short=0, relative_momentum_long=0,
                    momentum_acceleration=0, score=0
                )

        # Full momentum calculation
        asset_ret_5 = ((asset_candles[-1].close / asset_candles[-self.momentum_periods[0]].close - 1) * 100)
        spy_ret_5 = ((spy_candles[-1].close / spy_candles[-self.momentum_periods[0]].close - 1) * 100)
        asset_ret_20 = ((asset_candles[-1].close / asset_candles[-self.momentum_periods[1]].close - 1) * 100)
        spy_ret_20 = ((spy_candles[-1].close / spy_candles[-self.momentum_periods[1]].close - 1) * 100)

        rel_mom_short = asset_ret_5 - spy_ret_5
        rel_mom_long = asset_ret_20 - spy_ret_20

        relative_acceleration = 0
        if len(asset_candles) >= self.momentum_periods[1] + 5:
            asset_recent_mom = (asset_candles[-1].close / asset_candles[-5].close - 1) * 100
            asset_earlier_mom = (asset_candles[-5].close / asset_candles[-10].close - 1) * 100
            spy_recent_mom = (spy_candles[-1].close / spy_candles[-5].close - 1) * 100
            spy_earlier_mom = (spy_candles[-5].close / spy_candles[-10].close - 1) * 100

            asset_mom_acceleration = asset_recent_mom - asset_earlier_mom
            spy_mom_acceleration = spy_recent_mom - spy_earlier_mom
            relative_acceleration = asset_mom_acceleration - spy_mom_acceleration

        momentum_alignment = 1.0 if (rel_mom_short > 0 and rel_mom_long > 0) or \
                                    (rel_mom_short < 0 and rel_mom_long < 0) else 0.5

        weighted_momentum = (rel_mom_short * 0.4 + rel_mom_long * 0.3 + relative_acceleration * 0.3)
        score = np.tanh(weighted_momentum / 5) * momentum_alignment

        return MomentumAnalysis(
            asset_return_5bar=asset_ret_5,
            asset_return_20bar=asset_ret_20,
            spy_return_5bar=spy_ret_5,
            spy_return_20bar=spy_ret_20,
            relative_momentum_short=rel_mom_short,
            relative_momentum_long=rel_mom_long,
            momentum_acceleration=relative_acceleration,
            score=score
        )

    def analyze_volume_component(self, asset_candle, spy_candle,
                                 asset_candles_history: List, spy_candles_history: List) -> VolumeAnalysis:
        """Analyze volume using Candle objects"""
        if len(asset_candles_history) < 2:
            return VolumeAnalysis(
                asset_volume_ratio=1, spy_volume_ratio=1, relative_volume=0,
                asset_obv_trend="Flat", volume_price_correlation=0, score=0
            )

        # Calculate volume ratios
        asset_volumes = [c.volume for c in asset_candles_history[-self.volume_lookback:]]
        spy_volumes = [c.volume for c in spy_candles_history[-self.volume_lookback:]]

        asset_avg_vol = np.mean(asset_volumes) if asset_volumes else asset_candle.volume
        spy_avg_vol = np.mean(spy_volumes) if spy_volumes else spy_candle.volume

        asset_vol_ratio = asset_candle.volume / asset_avg_vol if asset_avg_vol > 0 else 1
        spy_vol_ratio = spy_candle.volume / spy_avg_vol if spy_avg_vol > 0 else 1

        relative_volume = asset_vol_ratio - spy_vol_ratio

        # Calculate OBV trend
        obv_trend = "Flat"
        if len(asset_candles_history) >= 10:
            obv = 0
            for i in range(1, min(10, len(asset_candles_history))):
                if asset_candles_history[-i].close > asset_candles_history[-i - 1].close:
                    obv += asset_candles_history[-i].volume
                elif asset_candles_history[-i].close < asset_candles_history[-i - 1].close:
                    obv -= asset_candles_history[-i].volume

            if obv > 0:
                obv_trend = "Rising"
            elif obv < 0:
                obv_trend = "Falling"

        # Volume-price correlation
        prev_candle = asset_candles_history[-2]
        price_change_pct = ((asset_candle.close - prev_candle.close) / prev_candle.close * 100)

        vol_confirmation = 0
        if abs(price_change_pct) > 1:
            if asset_vol_ratio > 1.5:
                vol_confirmation = 1.0
            elif asset_vol_ratio > 1.2:
                vol_confirmation = 0.7
            elif asset_vol_ratio < 0.8:
                vol_confirmation = -0.5
            else:
                vol_confirmation = 0.3
        else:
            if asset_vol_ratio > 2.0:
                vol_confirmation = 0.5

        obv_factor = 0.3 if obv_trend == "Rising" else -0.3 if obv_trend == "Falling" else 0

        if price_change_pct > 0:
            score = np.tanh(relative_volume * vol_confirmation) * 0.7 + obv_factor * 0.3
        elif price_change_pct < 0:
            score = -np.tanh(abs(relative_volume) * vol_confirmation) * 0.7 + obv_factor * 0.3
        else:
            score = obv_factor

        return VolumeAnalysis(
            asset_volume_ratio=asset_vol_ratio,
            spy_volume_ratio=spy_vol_ratio,
            relative_volume=relative_volume,
            asset_obv_trend=obv_trend,
            volume_price_correlation=vol_confirmation,
            score=score
        )

    def analyze_candlestick_component(self, asset_candle, spy_candle,
                                      asset_prev_candle=None, spy_prev_candle=None,
                                      asset_candles_history=None, spy_candles_history=None) -> CandlestickAnalysis:
        """Analyze candlestick patterns using Candle objects"""

        # Use VWAP and TSL as support/resistance levels
        asset_support = min(asset_candle.vwap, asset_candle.tsl) if asset_candle.vwap and asset_candle.tsl else None
        asset_resistance = max(asset_candle.vwap, asset_candle.tsl) if asset_candle.vwap and asset_candle.tsl else None
        spy_support = min(spy_candle.vwap, spy_candle.tsl) if spy_candle.vwap and spy_candle.tsl else None
        spy_resistance = max(spy_candle.vwap, spy_candle.tsl) if spy_candle.vwap and spy_candle.tsl else None

        # Identify patterns
        asset_pattern, asset_strength = self.pattern_analyzer.identify_single_pattern(
            asset_candle, asset_prev_candle, asset_support, asset_resistance
        )

        spy_pattern, spy_strength = self.pattern_analyzer.identify_single_pattern(
            spy_candle, spy_prev_candle, spy_support, spy_resistance
        )

        # Check for multi-bar patterns if history available
        if asset_candles_history and len(asset_candles_history) >= 3:
            asset_multi, asset_multi_strength = self.pattern_analyzer.identify_multi_pattern(
                asset_candles_history[-3:]
            )
            if asset_multi != PatternType.NONE and abs(asset_multi_strength.value) > abs(asset_strength.value):
                asset_pattern, asset_strength = asset_multi, asset_multi_strength

        if spy_candles_history and len(spy_candles_history) >= 3:
            spy_multi, spy_multi_strength = self.pattern_analyzer.identify_multi_pattern(
                spy_candles_history[-3:]
            )
            if spy_multi != PatternType.NONE and abs(spy_multi_strength.value) > abs(spy_strength.value):
                spy_pattern, spy_strength = spy_multi, spy_multi_strength

        # Calculate divergence
        pattern_divergence = asset_strength.value - spy_strength.value

        # Check if at key levels
        at_key_level = False
        if asset_candle.vwap and asset_candle.tsl:
            if asset_pattern in [PatternType.HAMMER, PatternType.BULLISH_ENGULFING]:
                if abs(asset_candle.low - asset_candle.vwap) / asset_candle.vwap < 0.01 or \
                        abs(asset_candle.low - asset_candle.tsl) / asset_candle.tsl < 0.01:
                    at_key_level = True
            elif asset_pattern in [PatternType.SHOOTING_STAR, PatternType.BEARISH_ENGULFING]:
                if abs(asset_candle.high - asset_candle.vwap) / asset_candle.vwap < 0.01 or \
                        abs(asset_candle.high - asset_candle.tsl) / asset_candle.tsl < 0.01:
                    at_key_level = True

        # Check volume confirmation
        with_volume = False
        if asset_candles_history and len(asset_candles_history) >= 20:
            avg_vol = np.mean([c.volume for c in asset_candles_history[-20:]])
            if asset_candle.volume > avg_vol * 1.2:
                with_volume = True

        # Score calculation
        score = pattern_divergence / 4

        if asset_strength == CandlePattern.STRONG_BULLISH and spy_strength.value <= 0:
            score = min(1.0, score + 0.3)
        elif asset_strength == CandlePattern.STRONG_BEARISH and spy_strength.value >= 0:
            score = max(-1.0, score - 0.3)

        if at_key_level:
            score *= 1.2
        if with_volume:
            score *= 1.1

        score = np.clip(score, -1.0, 1.0)

        # Generate interpretation
        interpretation = f"Asset: {asset_pattern.value}, SPY: {spy_pattern.value}"
        if pattern_divergence > 0.5:
            interpretation += " | Bullish divergence"
        elif pattern_divergence < -0.5:
            interpretation += " | Bearish divergence"
        if at_key_level:
            interpretation += " | At key level"
        if with_volume:
            interpretation += " | Volume confirmed"

        return CandlestickAnalysis(
            asset_pattern=asset_pattern,
            asset_pattern_strength=asset_strength,
            spy_pattern=spy_pattern,
            spy_pattern_strength=spy_strength,
            pattern_divergence=pattern_divergence,
            at_key_level=at_key_level,
            with_volume=with_volume,
            interpretation=interpretation,
            score=score
        )

    def calculate_composite_score(self, vwap: VWAPAnalysis, st: SuperTrendAnalysis,
                                  mom: MomentumAnalysis, vol: VolumeAnalysis,
                                  candle: CandlestickAnalysis) -> Tuple[float, float, RelativeStrengthSignal]:
        """Calculate composite score with 5 components"""

        composite = (
                vwap.score * self.weights['vwap'] +
                st.score * self.weights['supertrend'] +
                mom.score * self.weights['momentum'] +
                vol.score * self.weights['volume'] +
                candle.score * self.weights['candlestick']
        )

        scores = [vwap.score, st.score, mom.score, vol.score, candle.score]
        agreement = sum(1 for s in scores if (s > 0 and composite > 0) or (s < 0 and composite < 0))
        confidence = agreement / 5

        if candle.at_key_level and candle.with_volume:
            confidence = min(1.0, confidence + 0.1)

        if composite > 0.6 and confidence > 0.7:
            signal = RelativeStrengthSignal.BEST
        elif composite > 0.3:
            signal = RelativeStrengthSignal.BETTER
        elif composite > 0.1:
            signal = RelativeStrengthSignal.GOOD
        elif composite < -0.6 and confidence > 0.7:
            signal = RelativeStrengthSignal.WORST
        elif composite < -0.3:
            signal = RelativeStrengthSignal.BAD
        elif composite < -0.1:
            signal = RelativeStrengthSignal.POOR
        else:
            signal = RelativeStrengthSignal.NEUTRAL

        return composite, confidence, signal

    async def check_entry_conditions(self, ticker: str, candles_15min: List,
                                     spy_candles_15min: List, report_bag: dict = None) :
        """
        Check entry conditions using Candle objects
        Returns True if strong relative strength is detected
        """
        if not candles_15min or not spy_candles_15min:
            logger.warning(f"Insufficient data for {ticker}")
            return False

        # Get current candles
        current_asset = candles_15min[-1]
        current_spy = spy_candles_15min[-1]

        # Get previous candles if available
        prev_asset = candles_15min[-2] if len(candles_15min) > 1 else None
        prev_spy = spy_candles_15min[-2] if len(spy_candles_15min) > 1 else None

        # Analyze components
        vwap_analysis = self.analyze_vwap_component(current_asset, current_spy)
        supertrend_analysis = self.analyze_supertrend_component(current_asset, current_spy)
        momentum_analysis = self.analyze_momentum_component(candles_15min, spy_candles_15min)
        volume_analysis = self.analyze_volume_component(
            current_asset, current_spy, candles_15min, spy_candles_15min
        )
        candlestick_analysis = self.analyze_candlestick_component(
            current_asset, current_spy, prev_asset, prev_spy,
            candles_15min, spy_candles_15min
        )

        # Calculate composite score
        composite, confidence, signal = self.calculate_composite_score(
            vwap_analysis, supertrend_analysis, momentum_analysis,
            volume_analysis, candlestick_analysis
        )

        # Create snapshot for reporting
        snapshot = ComprehensiveRSSnapshot(
            timestamp=current_asset.timestamp,
            ticker=ticker,
            asset_ohlc={
                'open': current_asset.open,
                'high': current_asset.high,
                'low': current_asset.low,
                'close': current_asset.close
            },
            spy_ohlc={
                'open': current_spy.open,
                'high': current_spy.high,
                'low': current_spy.low,
                'close': current_spy.close
            },
            vwap_analysis=vwap_analysis,
            supertrend_analysis=supertrend_analysis,
            momentum_analysis=momentum_analysis,
            volume_analysis=volume_analysis,
            candlestick_analysis=candlestick_analysis,
            composite_score=composite,
            signal=signal,
            confidence=confidence,
            interpretation=self.generate_interpretation(signal, composite, confidence, candlestick_analysis)
        )
        high_confidence_entry = False
        # Add to report bag if provided
        if report_bag is not None:
            report_bag['rs_analysis'] = {
                # 'snapshot': snapshot,
                'components': {
                    'vwap': vwap_analysis.score,
                    'supertrend': supertrend_analysis.score,
                    'momentum': momentum_analysis.score,
                    'volume': volume_analysis.score,
                    'candlestick': candlestick_analysis.score
                },
                'composite': composite,
                'confidence': confidence,
                'signal': signal.name,
                'interpretation': snapshot.interpretation
            }

            # Add high confidence flag
            if confidence > 0.7 and composite > 0.5:
                high_confidence_entry = True
                report_bag['high_confidence_entry'] = True
                report_bag['entry_reason'] = f"Strong RS: {snapshot.interpretation}"

            # Check for key patterns
            if candlestick_analysis.at_key_level and candlestick_analysis.with_volume:
                report_bag['key_pattern'] = {
                    'pattern': candlestick_analysis.asset_pattern.value,
                    'at_level': True,
                    'with_volume': True
                }

        # Entry decision logic
        # Return True for strong bullish relative strength
        if signal in [RelativeStrengthSignal.BEST, RelativeStrengthSignal.BETTER]:
            if confidence >= 0.6:  # High confidence strong signal
                logger.debug(f"{ticker}: ENTRY SIGNAL - {signal.name} (Score: {composite:.3f}, Conf: {confidence:.1%})")
                return True, high_confidence_entry, signal
        elif signal == RelativeStrengthSignal.GOOD and confidence >= 0.8:
            # Very high confidence moderate signal
            logger.debug(
                f"{ticker}: ENTRY SIGNAL - High confidence {signal.name} (Score: {composite:.3f}, Conf: {confidence:.1%})")
            return True, high_confidence_entry, signal

        # Special case: Key pattern with strong divergence
        if candlestick_analysis.at_key_level and candlestick_analysis.with_volume:
            if candlestick_analysis.pattern_divergence > 2 and composite >= 0.3:
                logger.debug(
                    f"{ticker}: ENTRY SIGNAL - Key pattern divergence: {candlestick_analysis.asset_pattern.value}")
                return True, high_confidence_entry, signal

        logger.debug(f"{ticker}: No entry - {signal.name} (Score: {composite:.3f}, Conf: {confidence:.1%})")
        return False, high_confidence_entry, signal

    def generate_interpretation(self, signal: RelativeStrengthSignal, composite: float,
                                confidence: float, candle_analysis: CandlestickAnalysis) -> str:
        """Generate interpretation string"""
        parts = []

        if signal == RelativeStrengthSignal.BEST:
            parts.append(f"STRONG OUTPERFORM (Score: {composite:.2f}, Conf: {confidence:.0%})")
        elif signal == RelativeStrengthSignal.WORST:
            parts.append(f"STRONG UNDERPERFORM (Score: {composite:.2f}, Conf: {confidence:.0%})")
        else:
            parts.append(f"{signal.name} (Score: {composite:.2f})")

        if candle_analysis.asset_pattern != PatternType.NONE:
            if candle_analysis.at_key_level and candle_analysis.with_volume:
                parts.append(f"KEY PATTERN: {candle_analysis.asset_pattern.value}")

        return " | ".join(parts)