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


# Enhanced Enums with supply/demand patterns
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
    """Specific pattern identification - enhanced with supply/demand"""
    # Traditional patterns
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
    # Supply/Demand patterns
    DEMAND_ZONE = "Demand Zone"
    SUPPLY_ZONE = "Supply Zone"
    FLIP_ZONE = "Flip Zone"
    NONE = "None"


# New dataclass for supply/demand zone analysis
@dataclass
class ZoneAnalysis:
    """Supply and Demand zone analysis component"""
    asset_demand_zones: List[Dict]
    asset_supply_zones: List[Dict]
    spy_demand_zones: List[Dict]
    spy_supply_zones: List[Dict]
    asset_in_demand_zone: bool
    asset_in_supply_zone: bool
    spy_in_demand_zone: bool
    spy_in_supply_zone: bool
    zone_divergence: str  # "bullish", "bearish", "neutral"
    strongest_asset_zone: Optional[Dict]
    strongest_spy_zone: Optional[Dict]
    interpretation: str
    score: float


# Enhanced dataclasses
@dataclass
class CandlestickAnalysis:
    """Enhanced candlestick pattern analysis with zones"""
    asset_pattern: PatternType
    asset_pattern_strength: CandlePattern
    spy_pattern: PatternType
    spy_pattern_strength: CandlePattern
    pattern_divergence: float
    at_key_level: bool
    with_volume: bool
    # New zone-related fields
    at_demand_zone: bool
    at_supply_zone: bool
    zone_confluence: bool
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
    """Enhanced V5 snapshot with supply/demand zones"""
    timestamp: datetime
    ticker: str
    asset_ohlc: Dict
    spy_ohlc: Dict
    vwap_analysis: VWAPAnalysis
    supertrend_analysis: SuperTrendAnalysis
    momentum_analysis: MomentumAnalysis
    volume_analysis: VolumeAnalysis
    candlestick_analysis: CandlestickAnalysis
    zone_analysis: ZoneAnalysis  # New component
    composite_score: float
    signal: RelativeStrengthSignal
    confidence: float
    interpretation: str


class CandlestickPatternAnalyzer:
    """Enhanced analyzer with supply/demand zone detection"""

    @staticmethod
    def identify_demand_zone(candles: List, min_candles: int = 3) -> Dict:
        """
        Identify demand zones (areas of strong buying pressure)
        """
        if len(candles) < min_candles:
            return {"found": False}

        zones = []

        for i in range(len(candles) - min_candles):
            # Check for base formation (consolidation)
            base_candles = candles[i:i + min_candles]
            base_high = max(c.high for c in base_candles)
            base_low = min(c.low for c in base_candles)
            base_range = base_high - base_low
            avg_range = sum(c.high - c.low for c in base_candles) / len(base_candles)

            # Base should have small range (consolidation)
            if base_range < avg_range * 1.5:
                # Check for explosive move after base
                if i + min_candles < len(candles):
                    rally_candle = candles[i + min_candles]

                    # Strong bullish candle after base
                    if (rally_candle.close > rally_candle.open and
                            rally_candle.close > base_high and
                            (rally_candle.close - rally_candle.open) > avg_range * 1.5):
                        zones.append({
                            "type": "demand",
                            "zone_high": base_high,
                            "zone_low": base_low,
                            "strength": "strong" if (
                                                                rally_candle.close - rally_candle.open) > avg_range * 2 else "moderate",
                            "start_index": i,
                            "end_index": i + min_candles
                        })

        if zones:
            return {"found": True, "zones": zones}
        return {"found": False}

    @staticmethod
    def identify_supply_zone(candles: List, min_candles: int = 3) -> Dict:
        """
        Identify supply zones (areas of strong selling pressure)
        """
        if len(candles) < min_candles:
            return {"found": False}

        zones = []

        for i in range(len(candles) - min_candles):
            # Check for base formation (consolidation)
            base_candles = candles[i:i + min_candles]
            base_high = max(c.high for c in base_candles)
            base_low = min(c.low for c in base_candles)
            base_range = base_high - base_low
            avg_range = sum(c.high - c.low for c in base_candles) / len(base_candles)

            # Base should have small range (consolidation)
            if base_range < avg_range * 1.5:
                # Check for explosive move after base
                if i + min_candles < len(candles):
                    drop_candle = candles[i + min_candles]

                    # Strong bearish candle after base
                    if (drop_candle.close < drop_candle.open and
                            drop_candle.close < base_low and
                            (drop_candle.open - drop_candle.close) > avg_range * 1.5):
                        zones.append({
                            "type": "supply",
                            "zone_high": base_high,
                            "zone_low": base_low,
                            "strength": "strong" if (
                                                                drop_candle.open - drop_candle.close) > avg_range * 2 else "moderate",
                            "start_index": i,
                            "end_index": i + min_candles
                        })

        if zones:
            return {"found": True, "zones": zones}
        return {"found": False}

    @staticmethod
    def identify_flip_zone(candles: List, lookback: int = 20) -> Dict:
        """
        Identify flip zones (support becoming resistance or vice versa)
        """
        if len(candles) < lookback:
            return {"found": False}

        flip_zones = []

        # Identify recent swing highs and lows
        for i in range(lookback, len(candles) - 2):
            current = candles[i]
            prev = candles[i - 1]
            next_candle = candles[i + 1]

            # Swing high (potential resistance turned support)
            if current.high > prev.high and current.high > next_candle.high:
                # Check if price broke above and retested
                for j in range(i + 2, min(i + 10, len(candles))):
                    if candles[j].low <= current.high <= candles[j].high:
                        if candles[j].close > current.high:  # Held as support
                            flip_zones.append({
                                "type": "resistance_to_support",
                                "level": current.high,
                                "original_index": i,
                                "flip_index": j,
                                "strength": "confirmed"
                            })
                            break

            # Swing low (potential support turned resistance)
            if current.low < prev.low and current.low < next_candle.low:
                # Check if price broke below and retested
                for j in range(i + 2, min(i + 10, len(candles))):
                    if candles[j].low <= current.low <= candles[j].high:
                        if candles[j].close < current.low:  # Held as resistance
                            flip_zones.append({
                                "type": "support_to_resistance",
                                "level": current.low,
                                "original_index": i,
                                "flip_index": j,
                                "strength": "confirmed"
                            })
                            break

        if flip_zones:
            return {"found": True, "zones": flip_zones}
        return {"found": False}

    @staticmethod
    def identify_rally_base_rally(candles: List, min_base_candles: int = 2) -> Tuple[PatternType, CandlePattern]:
        """
        Identify Rally-Base-Rally (RBR) pattern
        """
        if len(candles) < min_base_candles + 2:
            return PatternType.NONE, CandlePattern.NEUTRAL

        # Look for pattern in recent candles
        for i in range(len(candles) - min_base_candles - 2):
            # Check for initial rally
            if candles[i].close > candles[i].open:
                rally1_strength = candles[i].close - candles[i].open

                # Check for base formation
                base_candles = candles[i + 1:i + 1 + min_base_candles]
                base_high = max(c.high for c in base_candles)
                base_low = min(c.low for c in base_candles)
                base_range = base_high - base_low

                # Base should be narrow (consolidation)
                if base_range < rally1_strength * 0.5:
                    # Check for continuation rally
                    if i + 1 + min_base_candles < len(candles):
                        rally2 = candles[i + 1 + min_base_candles]
                        if (rally2.close > rally2.open and
                                rally2.close > base_high and
                                (rally2.close - rally2.open) >= rally1_strength * 0.8):
                            return PatternType.DEMAND_ZONE, CandlePattern.STRONG_BULLISH

        return PatternType.NONE, CandlePattern.NEUTRAL

    @staticmethod
    def identify_drop_base_drop(candles: List, min_base_candles: int = 2) -> Tuple[PatternType, CandlePattern]:
        """
        Identify Drop-Base-Drop (DBD) pattern
        """
        if len(candles) < min_base_candles + 2:
            return PatternType.NONE, CandlePattern.NEUTRAL

        # Look for pattern in recent candles
        for i in range(len(candles) - min_base_candles - 2):
            # Check for initial drop
            if candles[i].close < candles[i].open:
                drop1_strength = candles[i].open - candles[i].close

                # Check for base formation
                base_candles = candles[i + 1:i + 1 + min_base_candles]
                base_high = max(c.high for c in base_candles)
                base_low = min(c.low for c in base_candles)
                base_range = base_high - base_low

                # Base should be narrow (consolidation)
                if base_range < drop1_strength * 0.5:
                    # Check for continuation drop
                    if i + 1 + min_base_candles < len(candles):
                        drop2 = candles[i + 1 + min_base_candles]
                        if (drop2.close < drop2.open and
                                drop2.close < base_low and
                                (drop2.open - drop2.close) >= drop1_strength * 0.8):
                            return PatternType.SUPPLY_ZONE, CandlePattern.STRONG_BEARISH

        return PatternType.NONE, CandlePattern.NEUTRAL

    @staticmethod
    def analyze_zones_strength(candles: List, lookback: int = 50) -> Dict:
        """
        Comprehensive analysis of supply and demand zones with strength scoring
        """
        result = {
            "demand_zones": [],
            "supply_zones": [],
            "flip_zones": [],
            "strongest_demand": None,
            "strongest_supply": None
        }

        if len(candles) < lookback:
            lookback = len(candles)

        # Identify demand zones
        demand_result = CandlestickPatternAnalyzer.identify_demand_zone(candles[-lookback:])
        if demand_result["found"]:
            result["demand_zones"] = demand_result["zones"]
            # Find strongest demand zone
            if result["demand_zones"]:
                result["strongest_demand"] = max(result["demand_zones"],
                                                 key=lambda x: 1 if x["strength"] == "strong" else 0)

        # Identify supply zones
        supply_result = CandlestickPatternAnalyzer.identify_supply_zone(candles[-lookback:])
        if supply_result["found"]:
            result["supply_zones"] = supply_result["zones"]
            # Find strongest supply zone
            if result["supply_zones"]:
                result["strongest_supply"] = max(result["supply_zones"],
                                                 key=lambda x: 1 if x["strength"] == "strong" else 0)

        # Identify flip zones
        flip_result = CandlestickPatternAnalyzer.identify_flip_zone(candles[-lookback:])
        if flip_result["found"]:
            result["flip_zones"] = flip_result["zones"]

        return result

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
        Identify three-bar patterns and supply/demand zones using list of Candle objects
        """
        if len(candles) < 3:
            return PatternType.NONE, CandlePattern.NEUTRAL

        # Check for Rally-Base-Rally (demand zone)
        rbr_type, rbr_pattern = CandlestickPatternAnalyzer.identify_rally_base_rally(candles)
        if rbr_type != PatternType.NONE:
            return rbr_type, rbr_pattern

        # Check for Drop-Base-Drop (supply zone)
        dbd_type, dbd_pattern = CandlestickPatternAnalyzer.identify_drop_base_drop(candles)
        if dbd_type != PatternType.NONE:
            return dbd_type, dbd_pattern

        # Get last 3 candles for traditional patterns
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
    Version 5: Enhanced with Supply/Demand Zone Analysis
    """

    def __init__(self, momentum_periods: List[int] = None,
                 volume_lookback: int = 20,
                 zone_lookback: int = 50,
                 component_weights: Dict = None):
        """
        Initialize V5 analyzer with zone detection
        """
        self.momentum_periods = momentum_periods or [5, 20]
        self.volume_lookback = volume_lookback
        self.zone_lookback = zone_lookback

        # Enhanced component weights for V5
        self.weights = component_weights or {
            'vwap': 0.15,
            'supertrend': 0.20,
            'momentum': 0.15,
            'volume': 0.15,
            'candlestick': 0.15,
            'zones': 0.20  # New weight for zone analysis
        }

        self.pattern_analyzer = CandlestickPatternAnalyzer()

    def analyze_zones_component(self, asset_candles: List, spy_candles: List,
                                current_asset_candle: Candle, current_spy_candle: Candle) -> ZoneAnalysis:
        """
        Analyze supply and demand zones for both asset and SPY
        """
        # Get zone analysis for both
        asset_zones = self.pattern_analyzer.analyze_zones_strength(asset_candles, self.zone_lookback)
        spy_zones = self.pattern_analyzer.analyze_zones_strength(spy_candles, self.zone_lookback)

        # Check if current price is in zones
        asset_in_demand = False
        asset_in_supply = False
        spy_in_demand = False
        spy_in_supply = False

        # Check asset position relative to zones
        for zone in asset_zones.get('demand_zones', []):
            if zone['zone_low'] <= current_asset_candle.low <= zone['zone_high']:
                asset_in_demand = True
                break

        for zone in asset_zones.get('supply_zones', []):
            if zone['zone_low'] <= current_asset_candle.high <= zone['zone_high']:
                asset_in_supply = True
                break

        # Check SPY position relative to zones
        for zone in spy_zones.get('demand_zones', []):
            if zone['zone_low'] <= current_spy_candle.low <= zone['zone_high']:
                spy_in_demand = True
                break

        for zone in spy_zones.get('supply_zones', []):
            if zone['zone_low'] <= current_spy_candle.high <= zone['zone_high']:
                spy_in_supply = True
                break

        # Determine zone divergence
        zone_divergence = "neutral"
        score = 0

        if asset_in_demand and not spy_in_demand:
            zone_divergence = "bullish"
            score = 0.8 if asset_zones['strongest_demand'] and \
                           asset_zones['strongest_demand']['strength'] == 'strong' else 0.5

        elif asset_in_supply and not spy_in_supply:
            zone_divergence = "bearish"
            score = -0.8 if asset_zones['strongest_supply'] and \
                            asset_zones['strongest_supply']['strength'] == 'strong' else -0.5

        elif asset_in_demand and spy_in_supply:
            zone_divergence = "bullish"
            score = 1.0  # Strong divergence

        elif asset_in_supply and spy_in_demand:
            zone_divergence = "bearish"
            score = -1.0  # Strong divergence

        elif asset_in_demand and spy_in_demand:
            # Both in demand zones - slight bullish if asset zone is stronger
            if (asset_zones['strongest_demand'] and spy_zones['strongest_demand']):
                asset_strength = 1 if asset_zones['strongest_demand']['strength'] == 'strong' else 0.5
                spy_strength = 1 if spy_zones['strongest_demand']['strength'] == 'strong' else 0.5
                score = (asset_strength - spy_strength) * 0.3
            else:
                score = 0.2

        elif asset_in_supply and spy_in_supply:
            # Both in supply zones - slight bearish if asset zone is stronger
            if (asset_zones['strongest_supply'] and spy_zones['strongest_supply']):
                asset_strength = 1 if asset_zones['strongest_supply']['strength'] == 'strong' else 0.5
                spy_strength = 1 if spy_zones['strongest_supply']['strength'] == 'strong' else 0.5
                score = -(asset_strength - spy_strength) * 0.3
            else:
                score = -0.2

        # Check for flip zones
        asset_flip_zones = [z for z in asset_zones.get('flip_zones', [])
                            if abs(z['level'] - current_asset_candle.close) / current_asset_candle.close < 0.01]

        if asset_flip_zones:
            if asset_flip_zones[0]['type'] == 'resistance_to_support':
                score = min(1.0, score + 0.3)
            else:
                score = max(-1.0, score - 0.3)

        # Generate interpretation
        interpretation_parts = []

        if zone_divergence == "bullish":
            interpretation_parts.append("Bullish zone divergence")
        elif zone_divergence == "bearish":
            interpretation_parts.append("Bearish zone divergence")

        if asset_in_demand:
            interpretation_parts.append("Asset at demand zone")
        if asset_in_supply:
            interpretation_parts.append("Asset at supply zone")

        if asset_flip_zones:
            interpretation_parts.append(f"At flip zone: {asset_flip_zones[0]['type']}")

        interpretation = " | ".join(interpretation_parts) if interpretation_parts else "No significant zones"

        return ZoneAnalysis(
            asset_demand_zones=asset_zones.get('demand_zones', []),
            asset_supply_zones=asset_zones.get('supply_zones', []),
            spy_demand_zones=spy_zones.get('demand_zones', []),
            spy_supply_zones=spy_zones.get('supply_zones', []),
            asset_in_demand_zone=asset_in_demand,
            asset_in_supply_zone=asset_in_supply,
            spy_in_demand_zone=spy_in_demand,
            spy_in_supply_zone=spy_in_supply,
            zone_divergence=zone_divergence,
            strongest_asset_zone=asset_zones.get('strongest_demand') or asset_zones.get('strongest_supply'),
            strongest_spy_zone=spy_zones.get('strongest_demand') or spy_zones.get('strongest_supply'),
            interpretation=interpretation,
            score=score
        )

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
                                      asset_candles_history=None, spy_candles_history=None,
                                      zone_analysis=None) -> CandlestickAnalysis:
        """Enhanced candlestick analysis with zone integration"""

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

        # NEW: Check if at supply/demand zones
        at_demand_zone = False
        at_supply_zone = False
        zone_confluence = False

        if zone_analysis:
            at_demand_zone = zone_analysis.asset_in_demand_zone
            at_supply_zone = zone_analysis.asset_in_supply_zone

            # Check for zone confluence with pattern
            if at_demand_zone and asset_pattern in [PatternType.HAMMER, PatternType.BULLISH_ENGULFING,
                                                    PatternType.MORNING_STAR, PatternType.PIN_BAR_BULL]:
                zone_confluence = True
            elif at_supply_zone and asset_pattern in [PatternType.SHOOTING_STAR, PatternType.BEARISH_ENGULFING,
                                                      PatternType.EVENING_STAR, PatternType.PIN_BAR_BEAR]:
                zone_confluence = True

        # Score calculation with zone enhancement
        score = pattern_divergence / 4

        if asset_strength == CandlePattern.STRONG_BULLISH and spy_strength.value <= 0:
            score = min(1.0, score + 0.3)
        elif asset_strength == CandlePattern.STRONG_BEARISH and spy_strength.value >= 0:
            score = max(-1.0, score - 0.3)

        if at_key_level:
            score *= 1.2
        if with_volume:
            score *= 1.1
        if zone_confluence:
            score *= 1.3  # Significant boost for zone confluence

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
        if zone_confluence:
            interpretation += " | Zone confluence"

        return CandlestickAnalysis(
            asset_pattern=asset_pattern,
            asset_pattern_strength=asset_strength,
            spy_pattern=spy_pattern,
            spy_pattern_strength=spy_strength,
            pattern_divergence=pattern_divergence,
            at_key_level=at_key_level,
            with_volume=with_volume,
            at_demand_zone=at_demand_zone,
            at_supply_zone=at_supply_zone,
            zone_confluence=zone_confluence,
            interpretation=interpretation,
            score=score
        )

    def calculate_composite_score(self, vwap: VWAPAnalysis, st: SuperTrendAnalysis,
                                  mom: MomentumAnalysis, vol: VolumeAnalysis,
                                  candle: CandlestickAnalysis, zone: ZoneAnalysis) -> Tuple[
        float, float, RelativeStrengthSignal]:
        """Calculate composite score with 6 components including zones"""

        composite = (
                vwap.score * self.weights['vwap'] +
                st.score * self.weights['supertrend'] +
                mom.score * self.weights['momentum'] +
                vol.score * self.weights['volume'] +
                candle.score * self.weights['candlestick'] +
                zone.score * self.weights['zones']
        )

        scores = [vwap.score, st.score, mom.score, vol.score, candle.score, zone.score]
        agreement = sum(1 for s in scores if (s > 0 and composite > 0) or (s < 0 and composite < 0))
        confidence = agreement / 6

        # Boost confidence for zone confluence
        if candle.zone_confluence:
            confidence = min(1.0, confidence + 0.15)
        elif candle.at_key_level and candle.with_volume:
            confidence = min(1.0, confidence + 0.1)

        # Signal determination with zone consideration
        if composite > 0.6 and confidence > 0.65:
            signal = RelativeStrengthSignal.BEST
        elif composite > 0.3:
            signal = RelativeStrengthSignal.BETTER
        elif composite > 0.1:
            signal = RelativeStrengthSignal.GOOD
        elif composite < -0.6 and confidence > 0.65:
            signal = RelativeStrengthSignal.WORST
        elif composite < -0.3:
            signal = RelativeStrengthSignal.BAD
        elif composite < -0.1:
            signal = RelativeStrengthSignal.POOR
        else:
            signal = RelativeStrengthSignal.NEUTRAL

        return composite, confidence, signal

    def _interpret_vwap_strength(self, relative_strength: float) -> str:
        """
        Provide interpretation of relative strength value.

        Parameters:
        -----------
        relative_strength : float
            The relative strength value

        Returns:
        --------
        str
            Interpretation of the strength
        """
        if relative_strength > 0.5:
            return "significantly outperforming"
        elif relative_strength > 0.2:
            return "moderately outperforming"
        elif relative_strength > 0:
            return "slightly outperforming"
        elif relative_strength > -0.2:
            return "slightly underperforming"
        elif relative_strength > -0.5:
            return "moderately underperforming"
        else:
            return "significantly underperforming"

    async def check_entry_conditions(self, ticker: str, candles_15min: List,
                               spy_candles_15min: List, report_bag: dict = None):
        """
        Enhanced entry condition checking with zone analysis
        Returns tuple: (entry_signal, high_confidence, signal_type)
        """
        if not candles_15min or not spy_candles_15min:
            logger.warning(f"Insufficient data for {ticker}")
            return False, False, RelativeStrengthSignal.NEUTRAL

        # Get current candles
        current_asset = candles_15min[-1]
        current_spy = spy_candles_15min[-1]

        # Get previous candles if available
        prev_asset = candles_15min[-2] if len(candles_15min) > 1 else None
        prev_spy = spy_candles_15min[-2] if len(spy_candles_15min) > 1 else None

        # NEW: Analyze zones first
        zone_analysis = self.analyze_zones_component(
            candles_15min, spy_candles_15min, current_asset, current_spy
        )

        # Analyze other components
        vwap_analysis = self.analyze_vwap_component(current_asset, current_spy)
        vwap_relative_strength = vwap_analysis.relative_distance
        report_bag['a_vwap_rs'] = vwap_analysis.relative_distance
        report_bag['a_vwap_rs_interpret'] = self._interpret_vwap_strength(vwap_analysis.relative_distance)
        supertrend_analysis = self.analyze_supertrend_component(current_asset, current_spy)
        momentum_analysis = self.analyze_momentum_component(candles_15min, spy_candles_15min)
        volume_analysis = self.analyze_volume_component(
            current_asset, current_spy, candles_15min, spy_candles_15min
        )

        # Enhanced candlestick analysis with zone context
        candlestick_analysis = self.analyze_candlestick_component(
            current_asset, current_spy, prev_asset, prev_spy,
            candles_15min, spy_candles_15min, zone_analysis
        )

        # Calculate composite score with zones
        composite, confidence, signal = self.calculate_composite_score(
            vwap_analysis, supertrend_analysis, momentum_analysis,
            volume_analysis, candlestick_analysis, zone_analysis
        )

        # Create enhanced snapshot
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
            zone_analysis=zone_analysis,
            composite_score=composite,
            signal=signal,
            confidence=confidence,
            interpretation=self.generate_interpretation(signal, composite, confidence,
                                                        candlestick_analysis, zone_analysis)
        )

        high_confidence_entry = False

        # Add to report bag if provided
        if report_bag is not None:
            report_bag['rs_analysis'] = {
                'components': {
                    'vwap': vwap_analysis.score,
                    'supertrend': supertrend_analysis.score,
                    'momentum': momentum_analysis.score,
                    'volume': volume_analysis.score,
                    'candlestick': candlestick_analysis.score,
                    'zones': zone_analysis.score
                },
                'composite': composite,
                'confidence': confidence,
                'signal': signal.name,
                'interpretation': snapshot.interpretation
            }

            # Zone-specific reporting
            if zone_analysis.asset_in_demand_zone or zone_analysis.asset_in_supply_zone:
                report_bag['zone_status'] = {
                    'in_demand_zone': zone_analysis.asset_in_demand_zone,
                    'in_supply_zone': zone_analysis.asset_in_supply_zone,
                    'zone_divergence': zone_analysis.zone_divergence,
                    'zone_interpretation': zone_analysis.interpretation
                }

            # High confidence flag with zone consideration
            if confidence > 0.65 and composite > 0.5:
                high_confidence_entry = True
                report_bag['high_confidence_entry'] = True
                report_bag['entry_reason'] = f"Strong RS: {snapshot.interpretation}"

            # Zone confluence reporting
            if candlestick_analysis.zone_confluence:
                report_bag['zone_confluence'] = {
                    'pattern': candlestick_analysis.asset_pattern.value,
                    'at_demand': candlestick_analysis.at_demand_zone,
                    'at_supply': candlestick_analysis.at_supply_zone,
                    'with_volume': candlestick_analysis.with_volume
                }

        # Enhanced entry decision logic with zones

        # Priority 1: Zone confluence with strong signal
        if candlestick_analysis.zone_confluence and signal in [RelativeStrengthSignal.BEST,
                                                               RelativeStrengthSignal.BETTER]:
            logger.debug(f"{ticker}: ZONE CONFLUENCE ENTRY - {signal.name} at {zone_analysis.zone_divergence} zone")
            return True, True, signal, vwap_relative_strength

        # Priority 2: Strong signals with good confidence
        if signal in [RelativeStrengthSignal.BEST, RelativeStrengthSignal.BETTER]:
            if confidence >= 0.6:
                logger.debug(f"{ticker}: ENTRY SIGNAL - {signal.name} (Score: {composite:.3f}, Conf: {confidence:.1%})")
                return True, high_confidence_entry, signal, vwap_relative_strength

        # Priority 3: Good signal with very high confidence
        elif signal == RelativeStrengthSignal.GOOD and confidence >= 0.75:
            logger.debug(
                f"{ticker}: ENTRY SIGNAL - High confidence {signal.name} (Score: {composite:.3f}, Conf: {confidence:.1%})")
            return True, high_confidence_entry, signal, vwap_relative_strength

        # Priority 4: Demand zone with bullish divergence
        if zone_analysis.asset_in_demand_zone and zone_analysis.zone_divergence == "bullish":
            if composite >= 0.25 and candlestick_analysis.pattern_divergence > 1:
                logger.debug(f"{ticker}: ENTRY SIGNAL - Demand zone with bullish divergence")
                return True, high_confidence_entry, signal, vwap_relative_strength

        # Priority 5: Key pattern with zone support
        if candlestick_analysis.at_key_level and candlestick_analysis.with_volume:
            if (
                    candlestick_analysis.at_demand_zone and candlestick_analysis.pattern_divergence > 2 and composite >= 0.2):
                logger.debug(
                    f"{ticker}: ENTRY SIGNAL - Key pattern at demand zone: {candlestick_analysis.asset_pattern.value}")
                return True, high_confidence_entry, signal

        logger.debug(f"{ticker}: No entry - {signal.name} (Score: {composite:.3f}, Conf: {confidence:.1%})")
        return False, high_confidence_entry, signal, vwap_relative_strength

    def generate_interpretation(self, signal: RelativeStrengthSignal, composite: float,
                                confidence: float, candle_analysis: CandlestickAnalysis,
                                zone_analysis: ZoneAnalysis = None) -> str:
        """Enhanced interpretation with zone context"""
        parts = []

        if signal == RelativeStrengthSignal.BEST:
            parts.append(f"STRONG OUTPERFORM (Score: {composite:.2f}, Conf: {confidence:.0%})")
        elif signal == RelativeStrengthSignal.WORST:
            parts.append(f"STRONG UNDERPERFORM (Score: {composite:.2f}, Conf: {confidence:.0%})")
        else:
            parts.append(f"{signal.name} (Score: {composite:.2f})")

        # Zone information
        if zone_analysis:
            if zone_analysis.asset_in_demand_zone:
                parts.append("AT DEMAND ZONE")
            elif zone_analysis.asset_in_supply_zone:
                parts.append("AT SUPPLY ZONE")

            if zone_analysis.zone_divergence == "bullish":
                parts.append("Bullish Zone Divergence")
            elif zone_analysis.zone_divergence == "bearish":
                parts.append("Bearish Zone Divergence")

        # Pattern information with zone confluence
        if candle_analysis.zone_confluence:
            parts.append(f"ZONE CONFLUENCE: {candle_analysis.asset_pattern.value}")
        elif candle_analysis.asset_pattern != PatternType.NONE:
            if candle_analysis.at_key_level and candle_analysis.with_volume:
                parts.append(f"KEY PATTERN: {candle_analysis.asset_pattern.value}")

        return " | ".join(parts)