import numpy as np
from datetime import datetime
from typing import Optional, Dict, List, Tuple
from enum import Enum
from dataclasses import dataclass
from services.candle_models import Candle
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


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
    Z_BOTTOM = "ZigZal Bottom"
    Z_TOP = "ZigZag Top"
    BULLISH_TWO_BAR_MOMENTUM = "Bullish Two-Bar Momentum"
    BULLISH_ENGULFING_CONT = "Bullish Engulfing Continuation"
    BEARISH_ENGULFING_CONT = "Bearish Engulfing Continuation"
    BEARISH_TWO_BAR_MOMENTUM = "Bearish Two-Bar Momentum"
    # Supply/Demand patterns
    DEMAND_ZONE = "Demand Zone"
    SUPPLY_ZONE = "Supply Zone"
    FLIP_ZONE = "Flip Zone"
    NONE = "None"


# Enhanced Enums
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


class VolatilityRegime(Enum):
    """Market volatility states"""
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"
    EXTREME = "extreme"


@dataclass
class CorrelationAnalysis:
    """Correlation (asset vs SPY) component"""
    correlation: float  # Pearson corr in [-1, 1]
    regime: str  # 'highly_correlated' | 'moderately_correlated' | 'uncorrelated' | 'inversely_correlated'
    score: float  # quality score in [-1, 1] (independence = +1)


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
class VolatilityAnalysis:
    """Volatility comparison component"""
    asset_atr: float
    asset_atr_pct: float  # ATR as % of price
    asset_bb_width: float
    asset_volatility_regime: VolatilityRegime
    spy_atr: float
    spy_atr_pct: float
    spy_bb_width: float
    spy_volatility_regime: VolatilityRegime
    relative_volatility: float
    volatility_divergence: str  # "contracting", "expanding", "stable"
    volatility_trend: str  # "increasing", "decreasing", "stable"
    score: float


@dataclass
class ComprehensiveRSSnapshot:
    """Simplified snapshot without Opening Range and Gap Analysis"""
    timestamp: datetime
    ticker: str
    asset_ohlc: Dict
    spy_ohlc: Dict
    vwap_analysis: VWAPAnalysis
    supertrend_analysis: SuperTrendAnalysis
    momentum_analysis: MomentumAnalysis
    volume_analysis: VolumeAnalysis
    correlation_analysis: CorrelationAnalysis
    volatility_analysis: VolatilityAnalysis
    composite_score: float
    signal: RelativeStrengthSignal
    confidence: float
    interpretation: str


def _is_finite(x) -> bool:
    return x is not None and np.isfinite(x)


class MarketCorrelationAnalyzer:
    """
    Simplified Version: Core correlation analysis with volatility
    """

    def __init__(self, momentum_periods: List[int] = None,
                 volume_lookback: int = 20,
                 atr_period: int = 12,
                 bb_period: int = 20,
                 bb_std: float = 2.0,
                 component_weights: Dict = None,
                 skip_high_corr: bool = False,
                 high_corr_threshold: float = 0.90,
                 gate_on_abs_corr: bool = False):

        self.momentum_periods = momentum_periods or [5, 20]
        self.volume_lookback = volume_lookback
        self.atr_period = atr_period
        self.bb_period = bb_period
        self.bb_std = bb_std

        # Simplified default weights without OR and Gap
        defaults = {
            'vwap': 0.25,
            'supertrend': 0.20,
            'momentum': 0.20,
            'volume': 0.15,
            'correlation': 0.10,
            'volatility': 0.10,
        }
        self.weights = component_weights or defaults
        self._normalize_weights()

        # Correlation gating parameters
        self.skip_high_corr = bool(skip_high_corr)
        self.high_corr_threshold = float(high_corr_threshold)
        self.gate_on_abs_corr = bool(gate_on_abs_corr)

    def _normalize_weights(self):
        s = float(sum(self.weights.values()))
        if s <= 0:
            return
        for k in self.weights:
            self.weights[k] = self.weights[k] / s

    @staticmethod
    def _calculate_atr(candles: List, period: int = 12) -> float:
        """Calculate Average True Range"""
        if len(candles) < 2:
            return 0.0

        true_ranges = []
        for i in range(1, len(candles)):
            high_low = candles[i].high - candles[i].low
            high_close = abs(candles[i].high - candles[i - 1].close)
            low_close = abs(candles[i].low - candles[i - 1].close)
            true_ranges.append(max(high_low, high_close, low_close))

        if not true_ranges:
            return 0.0

        # Use simple moving average for ATR
        return np.mean(true_ranges[-period:]) if len(true_ranges) >= period else np.mean(true_ranges)

    @staticmethod
    def _calculate_bollinger_bands(candles: List, period: int = 20, std_dev: float = 2.0) -> Tuple[float, float, float]:
        """Calculate Bollinger Bands - returns (upper, middle, lower)"""
        if len(candles) < period:
            closes = [c.close for c in candles]
        else:
            closes = [c.close for c in candles[-period:]]

        if not closes:
            return 0.0, 0.0, 0.0

        middle = np.mean(closes)
        std = np.std(closes)
        upper = middle + (std_dev * std)
        lower = middle - (std_dev * std)

        return upper, middle, lower

    @staticmethod
    def _returns_from_candles(candles, n):
        closes = [c.close for c in candles[-n:]]
        if len(closes) < 3:
            return np.array([])
        closes = np.array(closes, dtype=float)
        prev = closes[:-1]
        curr = closes[1:]
        safe = prev != 0
        ret = np.zeros_like(curr, dtype=float)
        ret[safe] = (curr[safe] - prev[safe]) / prev[safe]
        return ret

    @staticmethod
    def _compute_correlation(asset_candles, spy_candles, lookback=50) -> float:
        n = min(len(asset_candles), len(spy_candles), lookback)
        if n < 3:
            return 0.0
        ra = MarketCorrelationAnalyzer._returns_from_candles(asset_candles, n)
        rs = MarketCorrelationAnalyzer._returns_from_candles(spy_candles, n)
        if ra.size < 2 or rs.size < 2:
            return 0.0
        if np.std(ra) == 0 or np.std(rs) == 0:
            return 0.0
        corr = float(np.corrcoef(ra, rs)[0, 1])
        return float(np.clip(corr, -1.0, 1.0))

    def analyze_volatility_component(self, asset_candles: List, spy_candles: List) -> VolatilityAnalysis:
        """Analyze relative volatility between asset and SPY"""
        # Calculate ATR
        asset_atr = self._calculate_atr(asset_candles, self.atr_period)
        spy_atr = self._calculate_atr(spy_candles, self.atr_period)

        # ATR as percentage of price
        asset_price = asset_candles[-1].close if asset_candles else 0
        spy_price = spy_candles[-1].close if spy_candles else 0

        asset_atr_pct = (asset_atr / asset_price * 100) if asset_price > 0 else 0
        spy_atr_pct = (spy_atr / spy_price * 100) if spy_price > 0 else 0

        # Calculate Bollinger Band width
        asset_upper, asset_middle, asset_lower = self._calculate_bollinger_bands(asset_candles, self.bb_period,
                                                                                 self.bb_std)
        spy_upper, spy_middle, spy_lower = self._calculate_bollinger_bands(spy_candles, self.bb_period, self.bb_std)

        asset_bb_width = ((asset_upper - asset_lower) / asset_middle * 100) if asset_middle > 0 else 0
        spy_bb_width = ((spy_upper - spy_lower) / spy_middle * 100) if spy_middle > 0 else 0

        # Determine volatility regime based on ATR percentile
        def get_volatility_regime(atr_pct: float) -> VolatilityRegime:
            if atr_pct < 1.0:
                return VolatilityRegime.LOW
            elif atr_pct < 2.5:
                return VolatilityRegime.NORMAL
            elif atr_pct < 4.0:
                return VolatilityRegime.HIGH
            else:
                return VolatilityRegime.EXTREME

        asset_regime = get_volatility_regime(asset_atr_pct)
        spy_regime = get_volatility_regime(spy_atr_pct)

        # Relative volatility
        relative_vol = (asset_atr_pct / spy_atr_pct) if spy_atr_pct > 0 else 1.0

        # Volatility trend (comparing recent to historical)
        if len(asset_candles) >= self.atr_period * 2:
            old_atr = self._calculate_atr(asset_candles[-self.atr_period * 2:-self.atr_period], self.atr_period)
            if old_atr > 0:
                vol_change = (asset_atr - old_atr) / old_atr
                if vol_change > 0.2:
                    volatility_trend = "increasing"
                elif vol_change < -0.2:
                    volatility_trend = "decreasing"
                else:
                    volatility_trend = "stable"
            else:
                volatility_trend = "stable"
        else:
            volatility_trend = "stable"

        # Volatility divergence
        if asset_bb_width > spy_bb_width * 1.3:
            volatility_divergence = "expanding"
        elif asset_bb_width < spy_bb_width * 0.7:
            volatility_divergence = "contracting"
        else:
            volatility_divergence = "stable"

        # Scoring logic
        score = 0.0

        # Lower relative volatility is generally better for stability
        if relative_vol < 0.7:
            score += 0.3
        elif relative_vol > 1.5:
            score -= 0.2

        # Volatility contraction with upward momentum is bullish
        if volatility_divergence == "contracting" and len(asset_candles) >= 5:
            if asset_candles[-1].close > asset_candles[-5].close:
                score += 0.4  # Bullish volatility contraction

        # Low volatility regime is good for trend following
        if asset_regime == VolatilityRegime.LOW and spy_regime != VolatilityRegime.LOW:
            score += 0.2
        elif asset_regime == VolatilityRegime.EXTREME:
            score -= 0.3

        # Decreasing volatility is generally positive
        if volatility_trend == "decreasing":
            score += 0.1
        elif volatility_trend == "increasing" and asset_regime in [VolatilityRegime.HIGH, VolatilityRegime.EXTREME]:
            score -= 0.2

        score = float(np.clip(score, -1.0, 1.0))

        return VolatilityAnalysis(
            asset_atr=asset_atr,
            asset_atr_pct=asset_atr_pct,
            asset_bb_width=asset_bb_width,
            asset_volatility_regime=asset_regime,
            spy_atr=spy_atr,
            spy_atr_pct=spy_atr_pct,
            spy_bb_width=spy_bb_width,
            spy_volatility_regime=spy_regime,
            relative_volatility=relative_vol,
            volatility_divergence=volatility_divergence,
            volatility_trend=volatility_trend,
            score=score
        )

    def analyze_correlation_component(self, asset_candles, spy_candles, lookback=50) -> CorrelationAnalysis:
        corr = self._compute_correlation(asset_candles, spy_candles, lookback)
        if corr > 0.8:
            regime = "highly_correlated"
        elif corr > 0.4:
            regime = "moderately_correlated"
        elif corr > -0.4:
            regime = "uncorrelated"
        else:
            regime = "inversely_correlated"

        score = 2.0 * (1.0 - abs(corr)) - 1.0
        return CorrelationAnalysis(correlation=corr, regime=regime, score=float(np.clip(score, -1.0, 1.0)))

    def analyze_vwap_component(self, asset_candle, spy_candle) -> VWAPAnalysis:
        asset_vwap = asset_candle.vwap
        spy_vwap = spy_candle.vwap

        if not (_is_finite(asset_vwap) and _is_finite(spy_vwap) and asset_vwap != 0 and spy_vwap != 0):
            return VWAPAnalysis(
                asset_vwap=asset_candle.close, asset_distance_pct=0.0, asset_position="At",
                spy_vwap=spy_candle.close, spy_distance_pct=0.0, spy_position="At",
                relative_distance=0.0, score=0.0
            )

        asset_distance = ((asset_candle.close - asset_vwap) / asset_vwap) * 100.0
        spy_distance = ((spy_candle.close - spy_vwap) / spy_vwap) * 100.0

        band = 0.2

        def pos(x):
            if x > band: return "Above"
            if x < -band: return "Below"
            return "At"

        asset_pos = pos(asset_distance)
        spy_pos = pos(spy_distance)
        relative = asset_distance - spy_distance

        if asset_pos == "Above" and spy_pos == "Below":
            score = min(1.0, (asset_distance - spy_distance) / 5.0)
        elif asset_pos == "Below" and spy_pos == "Above":
            score = max(-1.0, (asset_distance - spy_distance) / 5.0)
        else:
            score = float(np.tanh(relative / 3.0))

        return VWAPAnalysis(
            asset_vwap=asset_vwap,
            asset_distance_pct=asset_distance,
            asset_position=asset_pos,
            spy_vwap=spy_vwap,
            spy_distance_pct=spy_distance,
            spy_position=spy_pos,
            relative_distance=relative,
            score=score
        )

    def analyze_supertrend_component(self, asset_candle, spy_candle) -> SuperTrendAnalysis:
        asset_tsl = asset_candle.tsl
        spy_tsl = spy_candle.tsl

        if not (_is_finite(asset_tsl) and _is_finite(spy_tsl) and asset_tsl != 0 and spy_tsl != 0):
            return SuperTrendAnalysis(
                asset_st=asset_candle.close, asset_direction=0, asset_distance_pct=0.0,
                spy_st=spy_candle.close, spy_direction=0, spy_distance_pct=0.0,
                alignment=TrendAlignment.MIXED, relative_distance=0.0, score=0.0
            )

        asset_distance = ((asset_candle.close - asset_tsl) / asset_tsl) * 100.0
        spy_distance = ((spy_candle.close - spy_tsl) / spy_tsl) * 100.0

        a_dir = getattr(asset_candle, "supertrend", 0) or 0
        s_dir = getattr(spy_candle, "supertrend", 0) or 0

        if a_dir > 0 and s_dir < 0:
            alignment, score = TrendAlignment.BULLISH_DIVERGENCE, 1.0
        elif a_dir < 0 and s_dir > 0:
            alignment, score = TrendAlignment.BEARISH_DIVERGENCE, -1.0
        elif a_dir > 0 and s_dir > 0:
            alignment = TrendAlignment.BOTH_BULLISH
            score = float(np.tanh((asset_distance - spy_distance) / 3.0) * 0.5)
        elif a_dir < 0 and s_dir < 0:
            alignment = TrendAlignment.BOTH_BEARISH
            score = float(np.tanh((asset_distance - spy_distance) / 3.0) * 0.5)
        else:
            alignment, score = TrendAlignment.MIXED, 0.0

        return SuperTrendAnalysis(
            asset_st=asset_tsl, asset_direction=a_dir, asset_distance_pct=asset_distance,
            spy_st=spy_tsl, spy_direction=s_dir, spy_distance_pct=spy_distance,
            alignment=alignment,
            relative_distance=asset_distance - spy_distance,
            score=score
        )

    def analyze_momentum_component(self, asset_candles: List, spy_candles: List) -> MomentumAnalysis:
        min_required = max(self.momentum_periods)
        if len(asset_candles) < min_required or len(spy_candles) < min_required:
            if len(asset_candles) >= 2 and len(spy_candles) >= 2:
                asset_ret_short = ((asset_candles[-1].close / asset_candles[0].close - 1) * 100.0)
                spy_ret_short = ((spy_candles[-1].close / spy_candles[0].close - 1) * 100.0)
                return MomentumAnalysis(
                    asset_return_5bar=asset_ret_short, asset_return_20bar=0.0,
                    spy_return_5bar=spy_ret_short, spy_return_20bar=0.0,
                    relative_momentum_short=asset_ret_short - spy_ret_short,
                    relative_momentum_long=0.0, momentum_acceleration=0.0,
                    score=float(np.tanh((asset_ret_short - spy_ret_short) / 5.0) * 0.5)
                )
            return MomentumAnalysis(0, 0, 0, 0, 0, 0, 0, 0)

        p5, p20 = self.momentum_periods
        asset_ret_5 = ((asset_candles[-1].close / asset_candles[-p5].close - 1) * 100.0)
        spy_ret_5 = ((spy_candles[-1].close / spy_candles[-p5].close - 1) * 100.0)
        asset_ret_20 = ((asset_candles[-1].close / asset_candles[-p20].close - 1) * 100.0)
        spy_ret_20 = ((spy_candles[-1].close / spy_candles[-p20].close - 1) * 100.0)

        rel_mom_short = asset_ret_5 - spy_ret_5
        rel_mom_long = asset_ret_20 - spy_ret_20

        relative_acceleration = 0.0
        if len(asset_candles) >= 11 and len(spy_candles) >= 11:
            asset_recent_mom = (asset_candles[-1].close / asset_candles[-5].close - 1) * 100.0
            asset_earlier_mom = (asset_candles[-5].close / asset_candles[-10].close - 1) * 100.0
            spy_recent_mom = (spy_candles[-1].close / spy_candles[-5].close - 1) * 100.0
            spy_earlier_mom = (spy_candles[-5].close / spy_candles[-10].close - 1) * 100.0
            relative_acceleration = (asset_recent_mom - asset_earlier_mom) - (spy_recent_mom - spy_earlier_mom)

        momentum_alignment = 1.0 if (rel_mom_short > 0 and rel_mom_long > 0) or (
                rel_mom_short < 0 and rel_mom_long < 0) else 0.5
        weighted_momentum = rel_mom_short * 0.4 + rel_mom_long * 0.3 + relative_acceleration * 0.3
        score = float(np.tanh(weighted_momentum / 5.0) * momentum_alignment)

        return MomentumAnalysis(asset_ret_5, asset_ret_20, spy_ret_5, spy_ret_20,
                                rel_mom_short, rel_mom_long, relative_acceleration, score)

    def analyze_volume_component(self, asset_candle, spy_candle, asset_candles_history: List,
                                 spy_candles_history: List) -> VolumeAnalysis:
        if len(asset_candles_history) < 2 or len(spy_candles_history) < 2:
            return VolumeAnalysis(1.0, 1.0, 0.0, "Flat", 0.0, 0.0)

        asset_volumes = [c.volume for c in asset_candles_history[-self.volume_lookback:]]
        spy_volumes = [c.volume for c in spy_candles_history[-self.volume_lookback:]]
        asset_avg_vol = np.mean(asset_volumes) if len(asset_volumes) else float(asset_candle.volume or 1.0)
        spy_avg_vol = np.mean(spy_volumes) if len(spy_volumes) else float(spy_candle.volume or 1.0)
        if asset_avg_vol <= 0: asset_avg_vol = 1.0
        if spy_avg_vol <= 0: spy_avg_vol = 1.0

        asset_vol_ratio = float(asset_candle.volume) / asset_avg_vol
        spy_vol_ratio = float(spy_candle.volume) / spy_avg_vol
        relative_volume = asset_vol_ratio - spy_vol_ratio

        obv_trend = "Flat"
        if len(asset_candles_history) >= 11:
            obv = 0
            for i in range(1, 11):
                cur = asset_candles_history[-i]
                prev = asset_candles_history[-i - 1]
                if cur.close > prev.close:
                    obv += cur.volume
                elif cur.close < prev.close:
                    obv -= cur.volume
            obv_trend = "Rising" if obv > 0 else "Falling" if obv < 0 else "Flat"

        prev_candle = asset_candles_history[-2]
        if prev_candle.close == 0:
            price_change_pct = 0.0
        else:
            price_change_pct = ((asset_candle.close - prev_candle.close) / prev_candle.close) * 100.0

        vol_confirmation = 0.0
        if abs(price_change_pct) > 1.0:
            if asset_vol_ratio > 1.5:
                vol_confirmation = 1.0
            elif asset_vol_ratio > 1.2:
                vol_confirmation = 0.7
            elif asset_vol_ratio < 0.8:
                vol_confirmation = -0.5
            else:
                vol_confirmation = 0.3
        else:
            if asset_vol_ratio > 2.0: vol_confirmation = 0.5

        obv_factor = 0.3 if obv_trend == "Rising" else (-0.3 if obv_trend == "Falling" else 0.0)

        if price_change_pct > 0:
            score = float(np.tanh(relative_volume * vol_confirmation) * 0.7 + obv_factor * 0.3)
        elif price_change_pct < 0:
            score = float(-np.tanh(abs(relative_volume) * vol_confirmation) * 0.7 + obv_factor * 0.3)
        else:
            score = float(obv_factor)

        return VolumeAnalysis(asset_vol_ratio, spy_vol_ratio, relative_volume, obv_trend, vol_confirmation, score)

    def calculate_composite_score(self, vwap: VWAPAnalysis, st: SuperTrendAnalysis,
                                  mom: MomentumAnalysis, vol: VolumeAnalysis,
                                  corr: CorrelationAnalysis, volatility: VolatilityAnalysis) -> Tuple[
        float, float, RelativeStrengthSignal]:
        """Calculate composite score with 6 components"""

        # Calculate weighted composite
        composite = (
                vwap.score * self.weights.get('vwap', 0) +
                st.score * self.weights.get('supertrend', 0) +
                mom.score * self.weights.get('momentum', 0) +
                vol.score * self.weights.get('volume', 0) +
                corr.score * self.weights.get('correlation', 0) +
                volatility.score * self.weights.get('volatility', 0)
        )

        scores = [vwap.score, st.score, mom.score, vol.score, corr.score, volatility.score]

        agreement = sum(1 for s in scores if (s > 0 and composite > 0) or (s < 0 and composite < 0))
        confidence = agreement / len(scores)

        # Signal determination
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
        """Provide interpretation of relative strength value."""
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

    def check_entry_conditions(self, ticker: str, candles_15min: List,
                               spy_candles_15min: List, report_bag: dict = None):
        if not candles_15min or not spy_candles_15min:
            logger.warning(f"Insufficient data for {ticker}")
            return False, False, RelativeStrengthSignal.NEUTRAL, 0.0, None

        if report_bag is None:
            report_bag = {}

        current_asset = candles_15min[-1]
        current_spy = spy_candles_15min[-1]

        # Analyze all components
        vwap_analysis = self.analyze_vwap_component(current_asset, current_spy)
        supertrend_analysis = self.analyze_supertrend_component(current_asset, current_spy)
        momentum_analysis = self.analyze_momentum_component(candles_15min, spy_candles_15min)
        volume_analysis = self.analyze_volume_component(current_asset, current_spy, candles_15min, spy_candles_15min)
        correlation_analysis = self.analyze_correlation_component(candles_15min, spy_candles_15min, lookback=50)
        volatility_analysis = self.analyze_volatility_component(candles_15min, spy_candles_15min)

        # High-correlation gating
        corr_val = correlation_analysis.correlation
        corr_for_gate = abs(corr_val) if self.gate_on_abs_corr else corr_val
        if self.skip_high_corr and corr_for_gate >= self.high_corr_threshold:
            if report_bag is not None:
                report_bag.setdefault('filters', {})
                report_bag['filters']['correlation_gate'] = {
                    'skipped': True,
                    'correlation': corr_val,
                    'threshold': self.high_corr_threshold,
                    'mode': 'abs' if self.gate_on_abs_corr else 'positive_only',
                    'reason': 'High correlation with SPY — skipping entry'
                }
            logger.debug(f"{ticker}: GATED by correlation (corr={corr_val:.2f} ≥ {self.high_corr_threshold})")
            return False, False, RelativeStrengthSignal.NEUTRAL, float(vwap_analysis.relative_distance), None

        vwap_relative_strength = float(vwap_analysis.relative_distance)
        report_bag['a_vwap_rs'] = vwap_relative_strength
        report_bag['a_vwap_rs_interpret'] = self._interpret_vwap_strength(vwap_relative_strength)

        composite, confidence, signal = self.calculate_composite_score(
            vwap_analysis, supertrend_analysis, momentum_analysis,
            volume_analysis, correlation_analysis, volatility_analysis
        )

        snapshot = ComprehensiveRSSnapshot(
            timestamp=current_asset.timestamp,
            ticker=ticker,
            asset_ohlc={'open': current_asset.open, 'high': current_asset.high, 'low': current_asset.low,
                        'close': current_asset.close},
            spy_ohlc={'open': current_spy.open, 'high': current_spy.high, 'low': current_spy.low,
                      'close': current_spy.close},
            vwap_analysis=vwap_analysis,
            supertrend_analysis=supertrend_analysis,
            momentum_analysis=momentum_analysis,
            volume_analysis=volume_analysis,
            correlation_analysis=correlation_analysis,
            volatility_analysis=volatility_analysis,
            composite_score=composite,
            signal=signal,
            confidence=confidence,
            interpretation=self.generate_interpretation(
                signal, composite, confidence,
                volatility_analysis, correlation_analysis
            )
        )

        # Enrich report_bag
        report_bag['z_rs_analysis'] = {
            'components': {
                'vwap': vwap_analysis.score,
                'supertrend': supertrend_analysis.score,
                'momentum': momentum_analysis.score,
                'volume': volume_analysis.score,
                'correlation': correlation_analysis.score,
                'volatility': volatility_analysis.score,
            },
            'correlation': {
                'value': correlation_analysis.correlation,
                'regime': correlation_analysis.regime
            },
            'volatility': {
                'asset_regime': volatility_analysis.asset_volatility_regime.value,
                'relative_vol': volatility_analysis.relative_volatility,
                'trend': volatility_analysis.volatility_trend
            },
            'composite': round(composite,5),
            'confidence': round(confidence, 4),
            'signal': signal.name,
            'interpretation': snapshot.interpretation
        }

        high_confidence_entry = False
        if confidence > 0.65 and composite > 0.5:
            high_confidence_entry = True
            report_bag['high_confidence_entry'] = True
            report_bag['entry_reason'] = f"Strong RS: {snapshot.interpretation}"

        # Simplified entry conditions without OR and Gap

        # Volatility contraction with bullish alignment
        if (volatility_analysis.volatility_divergence == "contracting" and
                volatility_analysis.asset_volatility_regime == VolatilityRegime.LOW and
                supertrend_analysis.alignment == TrendAlignment.BOTH_BULLISH):
            if composite > 0.25:
                logger.debug(f"{ticker}: ENTRY - Volatility contraction breakout setup")
                return True, high_confidence_entry, signal, vwap_relative_strength, snapshot

        # Standard entry conditions
        if signal in (RelativeStrengthSignal.BEST, RelativeStrengthSignal.BETTER) and confidence >= 0.6:
            logger.debug(f"{ticker}: ENTRY SIGNAL - {signal.name} (Score: {composite:.3f}, Conf: {confidence:.1%})")
            return True, high_confidence_entry, signal, vwap_relative_strength, snapshot

        if signal == RelativeStrengthSignal.GOOD and confidence >= 0.75:
            logger.debug(f"{ticker}: ENTRY SIGNAL - High confidence {signal.name}")
            return True, high_confidence_entry, signal, vwap_relative_strength, snapshot

        if signal == RelativeStrengthSignal.NEUTRAL:
            logger.debug(f"{ticker}: Neutral composite — forcing no entry.")
            return False, False, signal, vwap_relative_strength, snapshot

        logger.debug(f"{ticker}: No entry - {signal.name} (Score: {composite:.3f}, Conf: {confidence:.1%})")
        return False, high_confidence_entry, signal, vwap_relative_strength, snapshot

    def generate_interpretation(self, signal: RelativeStrengthSignal, composite: float, confidence: float,
                                volatility_analysis: VolatilityAnalysis = None,
                                correlation_analysis: CorrelationAnalysis = None) -> str:
        """Generate interpretation without OR and Gap context"""
        parts = []

        if signal == RelativeStrengthSignal.BEST:
            parts.append(f"STRONG OUTPERFORM (Score: {composite:.2f}, Conf: {confidence:.0%})")
        elif signal == RelativeStrengthSignal.WORST:
            parts.append(f"STRONG UNDERPERFORM (Score: {composite:.2f}, Conf: {confidence:.0%})")
        else:
            parts.append(f"{signal.name} (Score: {composite:.2f})")

        # Volatility context
        if volatility_analysis:
            parts.append(
                f"Vol: {volatility_analysis.asset_volatility_regime.value} ({volatility_analysis.volatility_trend})")

        # Correlation
        if correlation_analysis:
            parts.append(f"Corr {correlation_analysis.correlation:.2f}")

        return " | ".join(parts)
