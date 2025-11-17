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
class ComprehensiveRSSnapshot:
    """Simplified V5 snapshot without candlestick and zone analysis"""
    timestamp: datetime
    ticker: str
    asset_ohlc: Dict
    spy_ohlc: Dict
    vwap_analysis: VWAPAnalysis
    supertrend_analysis: SuperTrendAnalysis
    momentum_analysis: MomentumAnalysis
    volume_analysis: VolumeAnalysis
    correlation_analysis: CorrelationAnalysis
    composite_score: float
    signal: RelativeStrengthSignal
    confidence: float
    interpretation: str


def _is_finite(x) -> bool:
    return x is not None and np.isfinite(x)


class MarketCorrelationAnalyzer:
    """
    Version 5: Simplified without Candlestick and Zone Analysis
    """

    def __init__(self, momentum_periods: List[int] = None,
                 volume_lookback: int = 20,
                 component_weights: Dict = None,
                 skip_high_corr: bool = False,
                 high_corr_threshold: float = 0.90,
                 gate_on_abs_corr: bool = False):

        self.momentum_periods = momentum_periods or [5, 20]
        self.volume_lookback = volume_lookback

        # Updated default weights without candlestick and zones
        defaults = {
            'vwap': 0.30,
            'supertrend': 0.25,
            'momentum': 0.20,
            'volume': 0.15,
            'correlation': 0.10,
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
    def _returns_from_candles(candles, n):
        closes = [c.close for c in candles[-n:]]
        # guard degenerate
        if len(closes) < 3:
            return np.array([])
        closes = np.array(closes, dtype=float)
        prev = closes[:-1]
        curr = closes[1:]
        # percent returns (guard zero)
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

        # Quality score in [-1, 1]: independence → +1, (±)high correlation → -1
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

        band = 0.2  # % band for "At"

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
        # Need at least 11 most recent bars to reference -10 safely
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
            # last 10 transitions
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
                                  corr: CorrelationAnalysis) -> Tuple[float, float, RelativeStrengthSignal]:
        """Calculate composite score with 5 components (removed candlestick and zones)"""

        composite = (
                vwap.score * self.weights.get('vwap', 0) +
                st.score * self.weights.get('supertrend', 0) +
                mom.score * self.weights.get('momentum', 0) +
                vol.score * self.weights.get('volume', 0) +
                corr.score * self.weights.get('correlation', 0)
        )

        scores = [vwap.score, st.score, mom.score, vol.score, corr.score]
        agreement = sum(1 for s in scores if (s > 0 and composite > 0) or (s < 0 and composite < 0))
        confidence = agreement / len(scores)

        # Signal determination based on composite score and confidence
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

    def check_entry_conditions(self, ticker: str, candles_15min: List,
                               spy_candles_15min: List, report_bag: dict = None):
        if not candles_15min or not spy_candles_15min:
            logger.warning(f"Insufficient data for {ticker}")
            return False, False, RelativeStrengthSignal.NEUTRAL, 0.0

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
            return False, False, RelativeStrengthSignal.NEUTRAL, float(vwap_analysis.relative_distance)

        vwap_relative_strength = float(vwap_analysis.relative_distance)
        report_bag['a_vwap_rs'] = vwap_relative_strength
        report_bag['a_vwap_rs_interpret'] = self._interpret_vwap_strength(vwap_relative_strength)

        composite, confidence, signal = self.calculate_composite_score(
            vwap_analysis, supertrend_analysis, momentum_analysis,
            volume_analysis, correlation_analysis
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
            composite_score=composite,
            signal=signal,
            confidence=confidence,
            interpretation=self.generate_interpretation(signal, composite, confidence, correlation_analysis)
        )

        # Enrich report_bag
        report_bag['rs_analysis'] = {
            'components': {
                'vwap': vwap_analysis.score,
                'supertrend': supertrend_analysis.score,
                'momentum': momentum_analysis.score,
                'volume': volume_analysis.score,
                'correlation': correlation_analysis.score,
            },
            'correlation': {
                'value': correlation_analysis.correlation,
                'regime': correlation_analysis.regime
            },
            'composite': composite,
            'confidence': confidence,
            'signal': signal.name,
            'interpretation': snapshot.interpretation
        }

        high_confidence_entry = False
        if confidence > 0.65 and composite > 0.5:
            high_confidence_entry = True
            report_bag['high_confidence_entry'] = True
            report_bag['entry_reason'] = f"Strong RS: {snapshot.interpretation}"

        # Entry decision logic (simplified without candlestick/zone patterns)
        if signal in (RelativeStrengthSignal.BEST, RelativeStrengthSignal.BETTER) and confidence >= 0.6:
            logger.debug(f"{ticker}: ENTRY SIGNAL - {signal.name} (Score: {composite:.3f}, Conf: {confidence:.1%})")
            return True, high_confidence_entry, signal, vwap_relative_strength

        if signal == RelativeStrengthSignal.GOOD and confidence >= 0.75:
            logger.debug(
                f"{ticker}: ENTRY SIGNAL - High confidence {signal.name} (Score: {composite:.3f}, Conf: {confidence:.1%})")
            return True, high_confidence_entry, signal, vwap_relative_strength

        if signal == RelativeStrengthSignal.NEUTRAL:
            logger.debug(f"{ticker}: Neutral composite — forcing no entry.")
            return False, False, signal, vwap_relative_strength

        logger.debug(f"{ticker}: No entry - {signal.name} (Score: {composite:.3f}, Conf: {confidence:.1%})")
        return False, high_confidence_entry, signal, vwap_relative_strength

    def generate_interpretation(self,
                                signal: RelativeStrengthSignal,
                                composite: float,
                                confidence: float,
                                correlation_analysis: CorrelationAnalysis = None) -> str:
        """Generate interpretation without candlestick and zone context"""
        parts = []

        if signal == RelativeStrengthSignal.BEST:
            parts.append(f"STRONG OUTPERFORM (Score: {composite:.2f}, Conf: {confidence:.0%})")
        elif signal == RelativeStrengthSignal.WORST:
            parts.append(f"STRONG UNDERPERFORM (Score: {composite:.2f}, Conf: {confidence:.0%})")
        else:
            parts.append(f"{signal.name} (Score: {composite:.2f})")

        # Correlation information
        if correlation_analysis is not None:
            parts.append(
                f"Corr {correlation_analysis.correlation:.2f} — {correlation_analysis.regime.replace('_', ' ')}")

        return " | ".join(parts)