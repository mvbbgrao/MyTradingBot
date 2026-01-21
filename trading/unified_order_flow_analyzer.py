from __future__ import annotations

from typing import List, Dict, Optional, Tuple, Any
import math
from services.candle_models import Candle, MMR, VWAPBucket, FlowState
from trading.candle_enricher import CandleEnricher
from trading.pattern_analyzer import PatternAnalyzer
from trading.order_flow_models import (
    OFConfig, BaseFlowAnalysisResult, OrderFlowStrength, OrderFlowSignal, MMRResult,
    CandlePattern, PatternType, CandlestickContext, OFSScore, OrderFlowAnalysisResult,
    OrderFlowPattern, OrderFlowDirection, OrderFlowPsychology, SignalStrength, EntryQuality, OFSBaseScore,
    TradeabilityConfig, OFSDecision, TradeAction
)


# ===================== Analyzer =====================

class OrderFlowAnalyzer:
    def __init__(self, cfg: OFConfig = OFConfig()):
        self.cfg = cfg

        # Delegate enrichment and pattern analysis
        self.enricher = CandleEnricher(cfg)
        self.pattern_analyzer = PatternAnalyzer(cfg)

        # Keep for backward compatibility
        self._tz = self.enricher.get_timezone()
        self._rth_start_t = self.enricher._rth_start_t
        self._rth_end_t = self.enricher._rth_end_t

        # Pattern weight for scoring
        self.pattern_weight = getattr(cfg, 'pattern_weight', 0.15)

    # Delegate enrichment to enricher
    def enrich_all_sessions(self, candles, include_eth=False, vol_lookback=None):
        return self.enricher.enrich_all_sessions(candles, include_eth, vol_lookback)

    def enrich_session_today(self, candles, now=None, vol_lookback=None):
        return self.enricher.enrich_session_today(candles, now, vol_lookback)
    def _enrich_last_session(self, candles):
        return self.enricher.enrich_last_session(candles)

    def enrich_series(self, candles):
        return self.enricher.enrich_series(candles)

    # Keep helper access for internal use
    def _is_enriched(self, c):
        return self.enricher.is_enriched(c)

    def _calculate_simple_atr(self, candles, period=10):
        return self.enricher.calculate_simple_atr(candles, period)

    # ==================== PATTERN DELEGATION ====================

    def analyze_candlestick_context(self, candles):
        return self.pattern_analyzer.analyze_candlestick_context(candles)

    def _score_candlestick_pattern(self, ctx):
        return self.pattern_analyzer.score_pattern(ctx)

    def _check_pattern_confluence(self, analysis_result, ctx):
        flow_dir = getattr(analysis_result, 'direction', 'neutral')
        return self.pattern_analyzer.check_pattern_confluence(flow_dir, ctx)

    def _check_pattern_orderflow_alignment(self, base_result, ctx):
        return self.pattern_analyzer.check_pattern_orderflow_alignment(base_result, ctx)

    def _generate_entry_strategy(self, direction, candles, ctx):
        return self.pattern_analyzer.generate_entry_strategy(direction, candles, ctx)

    def _generate_stop_strategy(self, direction, candles, ctx):
        return self.pattern_analyzer.generate_stop_strategy(direction, candles, ctx)

    def _generate_target_strategy(self, direction, candles, ctx):
        return self.pattern_analyzer.generate_target_strategy(direction, candles, ctx)

    # Session helpers (delegate to enricher)
    def _session_id(self, dt):
        return self.enricher.get_session_id(dt)

    def _in_rth(self, dt):
        return self.enricher.is_in_rth(dt)

    def group_sessions(self, candles, include_eth=False):
        return self.enricher.group_sessions(candles, include_eth)

    # ==================== ADDITIONAL DELEGATIONS ====================

    def _linreg_slope(self, vals: List[float]) -> float:
        """Calculate linear regression slope - delegate to enricher."""
        return self.enricher._linreg_slope(vals)

    def _is_at_support(self, candles: List[Candle]) -> bool:
        """Check if at support level - delegate to pattern analyzer."""
        return self.pattern_analyzer._is_at_support(candles)

    def _is_at_resistance(self, candles: List[Candle]) -> bool:
        """Check if at resistance level - delegate to pattern analyzer."""
        return self.pattern_analyzer._is_at_resistance(candles)

    def _enrich_delta_calculations(self, c: Candle) -> None:
        """Enrich single candle with delta calculations - delegate to enricher."""
        self.enricher._enrich_delta_calculations(c)

    def _enhance_strength_with_pattern(self, base_strength, ctx, pattern_alignment) -> str:
        """Delegate to pattern analyzer."""
        return self.pattern_analyzer.enhance_strength_with_pattern(base_strength, ctx, pattern_alignment)

    # -------- higher-level helpers --------
    def _get_recent_session_cumdelta_and_bp(self, candles: List[Candle], k: int = 3) -> Tuple[float, float]:
        recent = candles[-k:]
        cumdelta_recent = sum((c.delta_proxy or 0.0) for c in recent)
        avg_bp_recent = sum((c.buying_pressure or 0.5) for c in recent) / max(1, len(recent))
        return cumdelta_recent, avg_bp_recent

    # -------- detectors --------
    def detect_absorption_from_fields(self, candles: List[Candle]) -> Dict[str, Any]:
        if not candles:
            return {'type': 'none', 'strength': 0}
        c = candles[-1]
        small_progress = (c.body_frac is not None and c.body_frac < self.cfg.small_body_frac_of_range)
        small_vs_atr = (c.range_vs_atr is not None and (c.range_vs_atr or 0) < 0.7)
        wick_ratio = 0.0
        if (c.range or 0.0) > 0:
            wick_ratio = max(c.upper_wick or 0.0, c.lower_wick or 0.0) / c.range

        vz = c.vol_z_session if c.vol_z_session is not None else (c.vol_z or 0.0)
        if (vz or 0.0) >= self.cfg.vol_z_spike and (
                small_progress or small_vs_atr or wick_ratio >= self.cfg.wick_ratio_threshold):
            bp = c.buying_pressure or 0.5
            strength = int(min(100,
                               (max(0.0, vz) + 1.0) * 20
                               + max(0.0, (1.0 - (c.body_frac or 0.0))) * 30
                               + wick_ratio * 30))
            if bp > 0.7:
                return {'type': 'buying_absorption', 'strength': strength,
                        'description': 'High volume with limited downside progress (buyers absorbing)'}
            if bp < 0.3:
                return {'type': 'selling_absorption', 'strength': strength,
                        'description': 'High volume with limited upside progress (sellers absorbing)'}
            return {'type': 'neutral_absorption', 'strength': max(40, strength // 2),
                    'description': 'High volume with indecision'}
        return {'type': 'none', 'strength': 0}

    def _detect_two_bar_flag(self, candles: List[Candle]) -> Dict[str, any]:
        """Detect two-bar continuation patterns (bullish and bearish).

        Looks for two consecutive strong directional bars with good volume.
        Returns {pattern, side, confidence, description} or {'pattern': 'none', 'confidence': 0}.
        """
        if len(candles) < 2:
            return {'pattern': 'none', 'confidence': 0}

        # Get the last two bars
        bar1 = candles[-2]
        bar2 = candles[-1]

        # Helper to get volume z-score
        def get_vz(x):
            return (x.vol_z_session if x.vol_z_session is not None else (x.vol_z or 0.0)) or 0.0

        # Calculate body and range metrics
        bar1_body = abs(bar1.close - bar1.open)
        bar2_body = abs(bar2.close - bar2.open)
        bar1_range = max(bar1.high - bar1.low, 1e-9)
        bar2_range = max(bar2.high - bar2.low, 1e-9)

        # Body fractions (how much of the range is body)
        bar1_bf = bar1_body / bar1_range
        bar2_bf = bar2_body / bar2_range

        # Volume z-scores
        bar1_vz = get_vz(bar1)
        bar2_vz = get_vz(bar2)

        cfg = self.cfg
        min_body_frac = getattr(cfg, 'flag_min_body_frac', 0.6)
        min_vol_z = getattr(cfg, 'flag_vol_spike_z', 1.0)

        # ---------------- Bullish two-bar continuation ----------------
        is_bar1_bull = bar1.close > bar1.open
        is_bar2_bull = bar2.close > bar2.open

        bull_flag = False
        bull_conf = 0.0
        bull_criteria = 0

        if is_bar1_bull and is_bar2_bull:
            # Bar 2 should close above bar 1's high (continuation/breakout)
            breakout_bull = bar2.close > bar1.high

            # Both bars should have strong bodies
            strong_bodies_bull = bar1_bf >= min_body_frac and bar2_bf >= min_body_frac

            # Bar 2 should be at least as strong as bar 1
            bar2_strength_bull = bar2_body >= bar1_body * 0.8

            # Volume should be elevated on both bars, especially bar 2
            good_volume_bull = bar1_vz >= min_vol_z * 0.7 and bar2_vz >= min_vol_z

            # Bar 2 should close near its high (strong close)
            bar2_close_loc = (bar2.close - bar2.low) / bar2_range
            strong_close_bull = bar2_close_loc >= 0.8  # Close in top 20% of range

            if breakout_bull:
                bull_criteria += 1
                bull_conf += 30
            if strong_bodies_bull:
                bull_criteria += 1
                bull_conf += 10
            if bar2_strength_bull:
                bull_criteria += 1
                bull_conf += 25
            if good_volume_bull:
                bull_criteria += 1
                bull_conf += 10
            if strong_close_bull:
                bull_criteria += 1
                bull_conf += 25

            bull_flag = bull_criteria >= 3

        if bull_flag:
            return {
                'pattern': 'two_bar_bull_continuation',
                'side': 'bull',
                'confidence': bull_conf,
                'description': f'Two consecutive bull bars with {bull_criteria}/5 criteria met',
            }

        # ---------------- Bearish two-bar continuation ----------------
        is_bar1_bear = bar1.close < bar1.open
        is_bar2_bear = bar2.close < bar2.open

        bear_flag = False
        bear_conf = 0.0
        bear_criteria = 0

        if is_bar1_bear and is_bar2_bear:
            # Bar 2 should close below bar 1's low (continuation/breakdown)
            breakout_bear = bar2.close < bar1.low

            # Both bars should have strong bodies
            strong_bodies_bear = bar1_bf >= min_body_frac and bar2_bf >= min_body_frac

            # Bar 2 should be at least as strong as bar 1
            bar2_strength_bear = bar2_body >= bar1_body * 0.8

            # Volume should be elevated on both bars, especially bar 2
            good_volume_bear = bar1_vz >= min_vol_z * 0.7 and bar2_vz >= min_vol_z

            # Bar 2 should close near its low (strong close)
            bar2_close_loc = (bar2.high - bar2.close) / bar2_range
            strong_close_bear = bar2_close_loc >= 0.8  # Close in bottom 20% of range

            if breakout_bear:
                bear_criteria += 1
                bear_conf += 30
            if strong_bodies_bear:
                bear_criteria += 1
                bear_conf += 10
            if bar2_strength_bear:
                bear_criteria += 1
                bear_conf += 25
            if good_volume_bear:
                bear_criteria += 1
                bear_conf += 10
            if strong_close_bear:
                bear_criteria += 1
                bear_conf += 25

            bear_flag = bear_criteria >= 3

        if bear_flag:
            return {
                'pattern': 'two_bar_bear_continuation',
                'side': 'bear',
                'confidence': bear_conf,
                'description': f'Two consecutive bear bars with {bear_criteria}/5 criteria met',
            }

        return {'pattern': 'none', 'confidence': 0}


    def _detect_inside_bar_with_context(self, candles: List[Candle]) -> Dict[str, Any]:
        """
        Enhanced inside bar detection with failed breakdown context
        and bullish/bearish bias assessment.
        """
        if len(candles) < 4:  # Need context before the inside bar
            return {'pattern': 'none', 'confidence': 0}

        # Check for inside bar (last bar inside previous bar)
        mother = candles[-2]
        inside = candles[-1]

        is_inside = (inside.high <= mother.high and inside.low >= mother.low)
        if not is_inside:
            return {'pattern': 'none', 'confidence': 0}

        # Check for failed breakdown/breakout context (bar before mother)
        if len(candles) >= 3:
            prior = candles[-3]

            # Failed breakdown: prior bar went below support but mother recovered
            failed_breakdown = (
                    prior.low < mother.low and  # Attempted breakdown
                    mother.close > prior.low and  # Recovery
                    mother.close > mother.open  # Bullish close on recovery
            )

            # Failed breakout: prior bar went above resistance but mother rejected
            failed_breakout = (
                    prior.high > mother.high and  # Attempted breakout
                    mother.close < prior.high and  # Rejection
                    mother.close < mother.open  # Bearish close on rejection
            )

            # Volume confirmation
            vol_spike_on_failure = (prior.vol_z_session or 0) > 1.0
            vol_dryup_on_inside = (inside.vol_z_session or 0) < 0.5

            if failed_breakdown and vol_spike_on_failure and vol_dryup_on_inside:
                confidence = 85
                # Boost confidence for strong recovery
                if mother.close > (mother.low + (mother.high - mother.low) * 0.66):
                    confidence += 10

                return {
                    'pattern': 'inside_bar_bullish_after_spring',
                    'confidence': min(95, confidence),
                    'description': 'Inside bar after failed breakdown (spring action) - strong bullish signal'
                }

            elif failed_breakout and vol_spike_on_failure and vol_dryup_on_inside:
                confidence = 85
                # Boost confidence for strong rejection
                if mother.close < (mother.high - (mother.high - mother.low) * 0.66):
                    confidence += 10

                return {
                    'pattern': 'inside_bar_bearish_after_upthrust',
                    'confidence': min(95, confidence),
                    'description': 'Inside bar after failed breakout (upthrust) - strong bearish signal'
                }

        # Standard inside bar without special context
        return {
            'pattern': 'inside_bar_neutral',
            'confidence': 60,
            'description': 'Inside bar consolidation - await breakout direction'
        }

    def detect_microstructure_from_fields(self, candles: List[Candle]) -> Dict[str, Any]:
        n = len(candles)
        if n < 3:
            return {'pattern': 'none', 'confidence': 0}
        patterns: List[Dict[str, Any]] = []
        inside_bar_context = self._detect_inside_bar_with_context(candles)
        if inside_bar_context.get('pattern') != 'none':
            patterns.append(inside_bar_context)
        # NEW: dedicated two-bar flag detector (higher priority than generic)
        tb = self._detect_two_bar_flag(candles)
        if tb.get('pattern') != 'none':
            # Normalize to existing return shape
            patterns.append({
                'pattern': tb['pattern'],
                'confidence': tb.get('confidence', 0),
                'description': tb.get('description', '')
            })
        # Inside-bar + breakout
        if n >= 3 and self.cfg.breakout_confirm:
            c1, c2, c3 = candles[-3], candles[-2], candles[-1]
            is_inside = (c2.high <= c1.high) and (c2.low >= c1.low)
            c3_body_frac = c3.body_frac or 0.0
            bull_break = c3.close > c1.high and c3_body_frac >= self.cfg.inside_breakout_min_body
            bear_break = c3.close < c1.low and c3_body_frac >= self.cfg.inside_breakout_min_body
            if is_inside and bull_break:
                patterns.append({'pattern': 'inside_bar_bullish_breakout', 'confidence': 85,
                                 'description': 'Bullish breakout from consolidation'})
            if is_inside and bear_break:
                patterns.append({'pattern': 'inside_bar_bearish_breakout', 'confidence': 85,
                                 'description': 'Bearish breakout from consolidation'})

        # Two-bar reversals
        c1, c2 = candles[-2], candles[-1]
        bear_then_bull = (c1.close < c1.open) and (c2.close > c2.open)
        bull_then_bear = (c1.close > c1.open) and (c2.close < c2.open)
        if bear_then_bull and c2.close > c1.high:
            if (c2.volume or 0) >= (c1.volume or 0):
                patterns.append(
                    {'pattern': 'two_bar_bullish_reversal', 'confidence': 88, 'description': 'Strong bullish reversal'})
            else:
                patterns.append(
                    {'pattern': 'two_bar_bullish_reversal', 'confidence': 65, 'description': 'Strong bullish reversal'})

        if bull_then_bear and c2.close < c1.low:
            if (c2.volume or 0) >= (c1.volume or 0):
                patterns.append(
                    {'pattern': 'two_bar_bearish_reversal', 'confidence': 88, 'description': 'Strong bearish reversal'})
            else:
                patterns.append(
                    {'pattern': 'two_bar_bearish_reversal', 'confidence': 65, 'description': 'Strong bearish reversal'})

        # Momentum flags (3 bars)
        if n >= 3:
            a, b, c = candles[-3], candles[-2], candles[-1]
            rng_a = abs(a.close - a.open)
            rng_b = abs(b.close - b.open)
            if (a.close > a.open and rng_b < self.cfg.pullback_frac_max * max(rng_a, 1e-9) and c.close > b.high):
                patterns.append({'pattern': 'bull_flag', 'confidence': 80, 'description': 'Bullish flag continuation'})
            if (a.close < a.open and rng_b < self.cfg.pullback_frac_max * max(rng_a, 1e-9) and c.close < b.low):
                patterns.append({'pattern': 'bear_flag', 'confidence': 80, 'description': 'Bearish flag continuation'})

        # Failed breakout reversals (5 bars)
        if n >= 5:
            prior_highs = [x.high for x in candles[-5:-2]]
            prior_lows = [x.low for x in candles[-5:-2]]
            c1, c2 = candles[-2], candles[-1]
            if prior_highs and c1.high > max(prior_highs) and c2.close < c1.low:
                if (c2.volume or 0) >= (c1.volume or 0):
                    patterns.append({'pattern': 'failed_breakout_bearish_reversal', 'confidence': 80,
                                     'description': 'Failed upside breakout with bearish reversal'})
                else:
                    patterns.append({'pattern': 'failed_breakout_bearish_reversal', 'confidence': 60,
                                     'description': 'Failed upside breakout with bearish reversal'})
            if prior_lows and c1.low < min(prior_lows) and c2.close > c1.high:
                if (c2.volume or 0) >= (c1.volume or 0):
                    patterns.append({'pattern': 'failed_breakout_bullish_reversal', 'confidence': 80,
                                     'description': 'Failed downside breakout with bullish reversal'})
                else:
                    patterns.append({'pattern': 'failed_breakout_bullish_reversal', 'confidence': 60,
                                     'description': 'Failed downside breakout with bullish reversal'})

        return max(patterns, key=lambda x: x['confidence']) if patterns else {'pattern': 'none', 'confidence': 0}

    def calculate_delta_divergence_from_fields(self, candles: List[Candle]) -> Dict[str, Any]:
        n = len(candles)
        look = self.cfg.divergence_lookback
        if n < max(6, look):
            return {'type': 'none', 'strength': 0}
        window = candles[-look:]
        prices = [c.close for c in window]
        deltas = [(c.delta_proxy or 0.0) for c in window]
        price_slope = self._linreg_slope(prices)
        delta_slope = self._linreg_slope(deltas)
        scale = abs(price_slope) + abs(delta_slope) + 1e-9
        strength = int(min(100, 100 * abs(price_slope - delta_slope) / (2 * scale)))
        if price_slope < -self.cfg.divergence_min_slope_gap and delta_slope > self.cfg.divergence_min_slope_gap:
            return {'type': 'bullish_divergence', 'strength': max(40, strength),
                    'description': 'Price trending down while delta proxy trends up'}
        if price_slope > self.cfg.divergence_min_slope_gap and delta_slope < -self.cfg.divergence_min_slope_gap:
            return {'type': 'bearish_divergence', 'strength': max(40, strength),
                    'description': 'Price trending up while delta proxy trends down'}
        return {'type': 'none', 'strength': 0}

    # -------- confidence components --------
    def _calculate_delta_agreement(self, c: Candle) -> float:
        dp = float(c.delta_proxy or 0.0)
        vd = float(c.vwap_delta or 0.0)
        rd = float(c.range_delta if c.range_delta is not None else dp)
        cd = float(c.composite_delta if c.composite_delta is not None else 0.5 * dp + 0.5 * vd)

        def _pair_agree(a, b) -> float:
            if a == 0.0 and b == 0.0:
                return 0.5
            if a * b > 0:
                mn = min(abs(a), abs(b));
                mx = max(abs(a), abs(b)) or 1.0
                return 0.6 + 0.4 * (mn / mx)
            denom = (abs(a) + abs(b)) or 1.0
            return 0.5 if (abs(a - b) / denom) < 0.25 else 0.25

        p1 = _pair_agree(dp, vd)
        p2 = _pair_agree(dp, rd)
        p3 = _pair_agree(vd, rd)
        comp_align = _pair_agree(cd, (dp + vd + rd) / 3.0)

        score = 100.0 * (0.45 * p1 + 0.25 * p2 + 0.20 * p3 + 0.10 * comp_align)
        return max(0.0, min(100.0, score))

    def _calculate_price_action_clarity(self, c: Candle) -> float:
        score = 0.0
        bf = c.body_frac or 0.0
        if bf > 0.7:
            score += 40.0
        elif bf > 0.5:
            score += 30.0
        elif bf > 0.3:
            score += 20.0
        else:
            score += 10.0
        upper_wick_ratio = (c.upper_wick or 0.0) / (c.range or 1.0)
        lower_wick_ratio = (c.lower_wick or 0.0) / (c.range or 1.0)
        if c.close > c.open:
            if lower_wick_ratio < 0.1:
                score += 30.0
            elif lower_wick_ratio < 0.3:
                score += 20.0
            elif upper_wick_ratio > 0.5:
                score += 5.0
            else:
                score += 15.0
        elif c.close < c.open:
            if upper_wick_ratio < 0.1:
                score += 30.0
            elif upper_wick_ratio < 0.3:
                score += 20.0
            elif lower_wick_ratio > 0.5:
                score += 5.0
            else:
                score += 15.0
        else:
            score += 10.0
        close_location = (c.close - c.low) / (c.range or 1.0)
        if close_location > 0.9 or close_location < 0.1:
            score += 30.0
        elif close_location > 0.7 or close_location < 0.3:
            score += 20.0
        else:
            score += 10.0
        return min(100.0, score)

    def _calculate_volume_quality(self, c: Candle, prev_candles: Optional[List[Candle]] = None) -> float:
        score = 50.0
        vz = c.vol_z_session if c.vol_z_session is not None else (c.vol_z or 0.0)
        if abs(vz) > 2.0:
            score += 25.0
        elif abs(vz) > 1.0:
            score += 15.0
        elif abs(vz) < 0.5:
            score -= 10.0

        if prev_candles and len(prev_candles) >= 3:
            recent_vols = [pc.volume or 0 for pc in prev_candles[-3:]]
            avg_recent = sum(recent_vols) / len(recent_vols)
            if (c.volume or 0) > avg_recent * 0.8 and (c.volume or 0) < avg_recent * 1.2:
                score += 15.0
            elif (c.volume or 0) > avg_recent * 2:
                score += 10.0
            elif (c.volume or 0) < avg_recent * 0.5:
                score -= 15.0

        vm = c.vol_mean_session or 0.0
        if vm > 0:
            relative_vol = (c.volume or 0.0) / vm
            if relative_vol > 1.5:
                score += 10.0

        return max(0, min(100, score))

    def _identify_trend(self, candles: List[Candle]) -> str:
        if len(candles) < 3:
            return 'unknown'
        closes = [c.close for c in candles[-8:]] if len(candles) >= 8 else [c.close for c in candles]
        slope = self._linreg_slope(closes)
        avg_range = sum((c.range if c.range is not None else c.high - c.low) for c in candles) / len(candles)
        normalized_slope = slope / (avg_range or 1.0)
        if normalized_slope > 0.02:
            return 'up'
        elif normalized_slope < -0.02:
            return 'down'
        else:
            return 'range'

    def get_trend_slope(self, candles: List[Candle]) -> float:
        if len(candles) < 2:
            return 0.0
        closes = [c.close for c in candles]
        slope = self._linreg_slope(closes)
        avg_range = sum((c.range if c.range is not None else c.high - c.low) for c in candles) / len(candles)
        return slope / (avg_range or 1.0)

    def _identify_key_levels(self, candles: List['Candle']) -> dict:
        """
        Robust support/resistance detection:
          - find swing pivots,
          - cluster nearby levels (ATR-scaled tolerance),
          - score by touches + recency,
          - return nearest strong support below and resistance above the last close.

        Returns:
          {
            'support': float,
            'resistance': float,
            'support_strength': float,
            'resistance_strength': float,
            'method': 'pivot_cluster',
          }
        Falls back to rolling min/max if insufficient pivots.
        """
        out = {'support': 0.0, 'resistance': 0.0, 'support_strength': 0.0, 'resistance_strength': 0.0,
               'method': 'fallback'}
        n = len(candles)
        if n < 10:
            # Thin data → fallback to simple min/max excluding last bar to avoid peeking
            highs = [c.high for c in candles[:-1]] or [candles[-1].high]
            lows = [c.low for c in candles[:-1]] or [candles[-1].low]
            out['resistance'] = max(highs)
            out['support'] = min(lows)
            return out

        last = candles[-1]
        last_close = last.close
        atr = last.atr or self._calculate_simple_atr(candles)
        atr = atr or max(1e-3, (max(c.high for c in candles) - min(c.low for c in candles)) / 200.0)

        # 1) Pivots (don’t peek: the finder already enforces a right window)
        piv_hi, piv_lo = self._find_pivots(candles, left=3, right=3)

        # If still nothing, fallback
        if not piv_hi and not piv_lo:
            highs = [c.high for c in candles[:-1]] or [candles[-1].high]
            lows = [c.low for c in candles[:-1]] or [candles[-1].low]
            out['resistance'] = max(highs)
            out['support'] = min(lows)
            return out

        # 2) Seed weights:
        #    - Give each pivot a base weight of 1.0
        #    - If the bar is a wide-range bar (range > 1.25*ATR), boost slightly
        def _wrb_weight(i):
            c = candles[i]
            rng = max(c.high - c.low, 1e-9)
            return 1.2 if rng > 1.25 * atr else 1.0

        hi_levels = [(p, i, _wrb_weight(i)) for (p, i) in piv_hi]
        lo_levels = [(p, i, _wrb_weight(i)) for (p, i) in piv_lo]

        # 3) Cluster with ATR-based tolerance (tight for liquid names; relax if ATR small)
        tol = max(atr * 0.25, last_close * 0.0008)  # ~0.08% floor
        hi_clusters = self._cluster_levels(hi_levels, tol=tol)
        lo_clusters = self._cluster_levels(lo_levels, tol=tol)

        # 4) Score clusters (touch count + recency)
        hi_scored = self._score_clusters(hi_clusters, last_idx=n - 1, atr=atr, decay=0.985)
        lo_scored = self._score_clusters(lo_clusters, last_idx=n - 1, atr=atr, decay=0.985)

        # 5) Select the nearest *strong* levels around price
        #    Prefer strongest among a small band above/below last_close
        res_cands = [cl for cl in hi_scored if cl['price'] >= last_close]
        sup_cands = [cl for cl in lo_scored if cl['price'] <= last_close]

        # If none on one side, take strongest overall from that side
        best_res = res_cands[0] if res_cands else (hi_scored[0] if hi_scored else None)
        best_sup = sup_cands[-1] if sup_cands else (lo_scored[0] if lo_scored else None)

        if best_res:
            out['resistance'] = float(best_res['price'])
            out['resistance_strength'] = float(best_res['score'])
        if best_sup:
            out['support'] = float(best_sup['price'])
            out['support_strength'] = float(best_sup['score'])

        out['method'] = 'pivot_cluster'
        return out

    def _range_position_between_levels(self, price: float, support: float, resistance: float) -> float:
        """
        Map price into [-1, +1] between support and resistance.
          -1.0  => exactly at support
          +1.0  => exactly at resistance
           0.0  => mid between the two
        If levels are invalid or equal, returns 0.0 (neutral).
        """
        if support is None or resistance is None:
            return 0.0
        if resistance <= support:
            return 0.0
        return ((price - support) / (resistance - support)) * 2.0 - 1.0

    def _calculate_market_structure_score(self, c, prev_candles=None) -> float:
        """
        Returns 0..100. Higher => structure is clearer/actionable.
        Considers trend, S/R strength, proximity (in ATR), edge vs mid, and breakout state.
        """
        if not prev_candles or len(prev_candles) < 12:
            return 50.0

        candles = prev_candles
        atr = c.atr or self._calculate_simple_atr(candles)
        atr = atr or max(1e-3, (max(x.high for x in candles) - min(x.low for x in candles)) / 200.0)

        # 1) Trend
        trend = self._identify_trend(candles[-12:])
        base = 50.0
        if trend == 'up':
            base += 12.0
        elif trend == 'down':
            base += 12.0
        else:
            base += 5.0  # range still gives some structure

        # 2) Key levels (pivot/cluster)
        levels = self._identify_key_levels(candles)  # returns support/resistance + strengths
        sup = levels.get('support')
        res = levels.get('resistance')
        sup_strength = float(levels.get('support_strength', 0.0) or 0.0)
        res_strength = float(levels.get('resistance_strength', 0.0) or 0.0)

        # 3) Proximity in ATRs
        d_sup = abs(c.low - sup) / atr if sup is not None else 9.99
        d_res = abs(c.high - res) / atr if res is not None else 9.99

        # 4) Position within the S/R range (-1=at support, +1=at resistance)
        pos = self._range_position_between_levels(c.close, sup, res) if (sup is not None and res is not None) else 0.0

        # 5) Mid-range penalty & edge bonuses
        # Mid region = within ~20% of the center of the S/R band
        mid_penalty = 0.0
        if -0.2 <= pos <= 0.2:
            # sitting in the middle of the box → structure less actionable
            mid_penalty = 8.0

        edge_bonus = 0.0
        # Near edges (within 0.5 ATR): boost because decisions are clearer
        if d_sup < 0.5:
            edge_bonus += 6.0 + min(6.0, sup_strength / 10.0)
        if d_res < 0.5:
            edge_bonus += 6.0 + min(6.0, res_strength / 10.0)

        # 6) Breakout logic (beyond a small buffer)
        breakout_bonus = 0.0
        breakout_buffer = 0.25 * atr  # tiny buffer to avoid tagging wicks
        is_breakout_up = (res is not None) and (c.close > res + breakout_buffer)
        is_breakout_dn = (sup is not None) and (c.close < sup - breakout_buffer)

        if is_breakout_up or is_breakout_dn:
            # Structure becomes clearer when the box resolves.
            breakout_bonus = 10.0
            # If the breakout aligns with trend, add a bit more clarity.
            if (trend == 'up' and is_breakout_up) or (trend == 'down' and is_breakout_dn):
                breakout_bonus += 5.0

        # 7) Directional caution: pushing into resistance on a strong bull bar is still “structured”
        # but risky; damp a little. Similarly for pushing into support on a strong bear bar.
        if d_res < 0.5 and (c.close > c.open):
            base -= 4.0
        if d_sup < 0.5 and (c.close < c.open):
            base -= 4.0

        # 8) Combine
        score = base + edge_bonus + breakout_bonus - mid_penalty

        # Clamp and persist context for debugging / audits
        score = float(min(100.0, max(0.0, score)))
        c.market_structure_context = {
            "trend": trend,
            "support": sup,
            "resistance": res,
            "support_strength": sup_strength,
            "resistance_strength": res_strength,
            "atr": atr,
            "d_sup_atr": d_sup,
            "d_res_atr": d_res,
            "pos_between_levels": pos,
            "edge_bonus": edge_bonus,
            "mid_penalty": mid_penalty,
            "breakout_bonus": breakout_bonus,
            "base": base,
            "final_score": score,
        }
        return score

    def _calculate_session_score(self, c: Candle) -> float:
        score = 50.0
        if c.in_rth:
            score += 20.0
        tf = getattr(c, 'timeframe', 15) or 15
        early_session_bars = 45 // tf  # 120 min = 2 hours
        mid_session_bars = 120 // tf  # 120 min = 2 hours
        lunch_session_bars = 240 // tf

        if c.session_index is not None:
            if c.session_index < early_session_bars:
                score -= 10.0
            elif early_session_bars <= c.session_index < mid_session_bars:
                score += 15.0
            elif mid_session_bars <= c.session_index < lunch_session_bars:
                score += 5.0
            elif c.session_index >= lunch_session_bars:
                score += 10.0
        if c.timestamp is not None:
            dow = c.timestamp.weekday()
            if dow in [1, 2, 3]:
                score += 5.0
            elif dow == 4:
                score -= 5.0
            elif dow == 0:
                score -= 10.0
        return max(0.0, min(100.0, score))

    def calculate_delta_confidence(self, c: Candle, prev_candles: Optional[List[Candle]] = None) -> float:
        agreement_score = self._calculate_delta_agreement(c)
        clarity_score = self._calculate_price_action_clarity(c)
        volume_score = self._calculate_volume_quality(c, prev_candles)
        structure_score = self._calculate_market_structure_score(c, prev_candles)
        session_score = self._calculate_session_score(c)

        weights = {'agreement': 0.30, 'clarity': 0.25, 'volume': 0.20, 'structure': 0.15, 'session': 0.10}
        scores = [agreement_score, clarity_score, volume_score, structure_score, session_score]
        keys = list(weights.keys())
        total_weight = sum(weights.values())
        weighted = sum(s * weights[k] / total_weight for s, k in zip(scores, keys))

        c.delta_confidence_components = {
            'agreement': agreement_score,
            'clarity': clarity_score,
            'volume': volume_score,
            'structure': structure_score,
            'session': session_score,
            'total': weighted,
        }
        return weighted

    # -------- momentum / volume profile / imbalance --------
    def calculate_momentum_score(self, candles: List[Candle]) -> float:
        """Smooth momentum in [-1,1] using tanh scaling."""
        if len(candles) < 3:
            return 0.0
        recent = candles[-self.cfg.momentum_recent:]
        if len(recent) < 2:
            return 0.0
        price_changes = [(recent[i].close - recent[i - 1].close) / max(recent[i - 1].close, 1e-12)
                         for i in range(1, len(recent))]
        vol_changes = [(recent[i].volume - recent[i - 1].volume) / max(recent[i - 1].volume, 1)
                       for i in range(1, len(recent))]
        avg_price_change = sum(price_changes) / len(price_changes)
        avg_vol_change = sum(vol_changes) / len(vol_changes)
        raw = avg_price_change * (1 + avg_vol_change) * 10.0
        return float(math.tanh(raw))

    def _calculate_momentum_acceleration(self, candles: List[Candle]) -> float:
        if len(candles) < (self.cfg.momentum_recent + self.cfg.momentum_earlier):
            return 0.0
        recent = self.calculate_momentum_score(candles[-self.cfg.momentum_recent:])
        earlier = self.calculate_momentum_score(
            candles[-(self.cfg.momentum_recent + self.cfg.momentum_earlier):-self.cfg.momentum_recent])
        return recent - earlier

    def _calculate_delta_trend(self, candles: List[Candle]) -> float:
        if len(candles) < 3:
            return 0.0
        deltas = []
        for c in candles:
            delta = c.composite_delta
            if delta is None:
                delta = c.delta_proxy or 0.0
            deltas.append(delta)
        return self._linreg_slope(deltas)

    def _analyze_volume_profile(self, candles: List[Candle]) -> Dict[str, Any]:
        sim_date = candles[-1].timestamp.date()
        days_candles = [c for c in candles if c.timestamp.date() == sim_date]
        look = min(self.cfg.volume_profile_lookback, len(days_candles))
        if len(candles) < look:
            return {'type': 'insufficient_data'}
        recent = candles[-look:]
        total_volume = sum((c.volume or 0) for c in recent)
        if total_volume == 0:
            return {'type': 'no_volume'}
        vwap = sum(c.close * (c.volume or 0) for c in recent) / total_volume
        above_vwap_vol = sum(c.volume or 0 for c in recent if c.close > c.vwap)
        below_vwap_vol = sum(c.volume or 0 for c in recent if c.close < c.vwap)
        ratio = above_vwap_vol / (below_vwap_vol or 1.0)
        if ratio > 1.5:
            return {'type': 'bullish', 'ratio': ratio, 'vwap': vwap}
        elif ratio < 0.67:
            return {'type': 'bearish', 'ratio': ratio, 'vwap': vwap}
        else:
            return {'type': 'balanced', 'ratio': ratio, 'vwap': vwap}

    def _analyze_volume_profile_v2(self, candles: List[Candle]) -> Dict[str, Any]:
        """
        Analyze intraday volume distribution vs the *current session VWAP*.
        Uses each candle's precalculated `c.vwap` only to obtain the latest session VWAP.
        Classification is based on comparing closes to a single baseline: the latest session VWAP.
        """
        if not candles:
            return {'type': 'insufficient_data'}

        # --- Session selection ---------------------------------------------------
        # Use the session of the last candle (same trading date). If you want "rolling N",
        # replace this with candles[-lookback:].
        last = candles[-1]
        session_date = last.timestamp.date()
        recent = [c for c in candles if c.timestamp.date() == session_date]

        session_vwap = last.vwap
        if session_vwap is None or not math.isfinite(session_vwap):
            return {'type': 'no_vwap', 'sample_size': len(recent)}

        # --- Split volume above/below the *same* VWAP baseline -------------------
        above = below = equal = 0.0
        for c in recent:
            vol = float(c.volume or 0.0)
            if vol <= 0:
                continue
            if c.close > c.vwap:
                above += vol
            elif c.close < c.vwap:
                below += vol
            else:
                equal += vol

        # Distribute exact-equals neutrally
        half = equal * 0.5
        above += half
        below += half

        total = above + below
        if total <= 0:
            return {'type': 'no_volume', 'sample_size': len(recent), 'vwap': session_vwap}

        # Metrics
        eps = 1e-8
        ratio = above / max(below, eps)  # >= 0
        imbalance = (above - below) / max(total, eps)  # [-1, 1]
        strength = min(1.0, max(0.0, abs(imbalance)))  # [0, 1]

        # Regime with neutral band around 1.0
        # Scale neutral band by timeframe: smaller TF = more noise = wider band
        tf = getattr(last, 'timeframe', 15) or 15
        neutral_ratio = 1.0 + 1.5 / tf  # 15min->1.1, 5min->1.3, 1min->2.5
        neutral_ratio = min(1.5, max(1.05, neutral_ratio))
        upper, lower = neutral_ratio, 1.0 / neutral_ratio
        if ratio > upper:
            vtype = 'bullish'
        elif ratio < lower:
            vtype = 'bearish'
        else:
            vtype = 'balanced'

        return {
            'type': vtype,
            'ratio': float(ratio),
            'imbalance': float(imbalance),
            'strength': float(strength),
            'vwap': float(session_vwap),
            'sample_size': len(recent),
            'session_date': str(session_date),
        }

    def _detect_order_flow_imbalance(self, candles: List[Candle], delta_field: str) -> Optional[Dict[str, Any]]:
        if len(candles) < 3:
            return None
        recent = candles[-3:]
        deltas = [getattr(c, delta_field, 0.0) for c in recent]
        volumes = [c.volume or 0 for c in recent]
        total_volume = sum(volumes)
        if total_volume <= 0:
            return None
        total_delta = sum(deltas)
        imbalance_ratio = abs(total_delta) / total_volume
        if imbalance_ratio > 0.7:
            t = 'extreme'
        elif imbalance_ratio > 0.4:
            t = 'moderate'
        else:
            t = 'balanced'
        direction = 'buy' if total_delta > 0 else 'sell' if total_delta < 0 else 'neutral'
        return {'type': t, 'direction': direction, 'ratio': imbalance_ratio}

    # -------- main analysis --------
    def _ensure_delta_calculations(self, candles: List[Candle], delta_type: str) -> None:
        span = max(self.cfg.confidence_lookback, self.cfg.divergence_lookback, self.cfg.volume_profile_lookback, 20)
        for c in candles[-span:]:
            self._enrich_delta_calculations(c)

    def _get_delta_field(self, delta_type: str) -> str:
        if delta_type == 'vwap':   return 'vwap_delta'
        if delta_type == 'proxy':  return 'delta_proxy'
        if delta_type == 'range':  return 'range_delta'  # <-- new
        return 'composite_delta'

    def analyze_base_flow_pattern(
            self,
            candles: List[Candle],
            is_simulated: bool = False,
            ensure_enriched: str = "session",
            delta_type: str = "composite",
            min_confidence: float = 50.0
    ) -> BaseFlowAnalysisResult:

        if not candles or len(candles) < 3:
            return self._insufficient_data_result()

        # sanity on last 3 bars
        for c in candles[-3:]:
            for attr in ('open', 'high', 'low', 'close', 'volume'):
                if not hasattr(c, attr):
                    return self._insufficient_data_result()

        # enrichment
        try:
            if is_simulated:
                if ensure_enriched == "all":
                    self.enrich_all_sessions(candles)
                elif ensure_enriched == "session":
                    if not self._is_enriched(candles[-1]):
                        self._enrich_last_session(candles)
                # else assume already enriched
                self._ensure_delta_calculations(candles, delta_type)
        except Exception:
            return self._insufficient_data_result()

        # confidence scoring
        lookback_for_confidence = min(self.cfg.confidence_lookback, len(candles))
        for i in range(len(candles) - lookback_for_confidence, len(candles)):
            if i > 0:
                prev = candles[:i]
                candles[i].delta_confidence = self.calculate_delta_confidence(candles[i], prev)

        recent = candles[-3:]
        avg_confidence = sum((c.delta_confidence or 50.0) for c in recent) / 3.0
        if avg_confidence < min_confidence:
            return self._low_confidence_result(avg_confidence)

        # momentum
        momentum_score = self.calculate_momentum_score(candles)
        candles[-1].momentum_score = momentum_score

        # deltas
        delta_field = self._get_delta_field(delta_type)
        weighted_delta_recent = sum(
            getattr(c, delta_field, 0.0) * (c.delta_confidence or 50.0) / 100.0
            for c in recent
        )
        avg_bp_recent = sum((c.buying_pressure or 0.5) for c in recent) / 3.0

        # detectors
        micro = self.detect_microstructure_from_fields(candles)
        absorp = self.detect_absorption_from_fields(candles)
        diver = self.calculate_delta_divergence_from_fields(candles)
        volume_profile = self._analyze_volume_profile(candles)
        order_flow_imbalance = self._detect_order_flow_imbalance(candles, delta_field)

        # attach to last
        last = candles[-1]
        last.micro_pattern = micro.get('pattern')
        last.micro_confidence = micro.get('confidence', 0)
        last.absorption_type = absorp.get('type')
        last.absorption_strength = absorp.get('strength', 0)
        last.divergence_type = diver.get('type')
        last.divergence_strength = diver.get('strength', 0)
        last.volume_profile = volume_profile
        last.order_flow_imbalance = order_flow_imbalance

        micro_confidence = micro.get('confidence', 0)
        absorption_type = absorp.get('type', 'none')
        absorption_strength = absorp.get('strength', 0)
        divergence_type = diver.get('type', 'none')
        divergence_strength = diver.get('strength', 0)

        # Decision tree
        # 1) Microstructure
        if micro_confidence >= 80 and micro.get('pattern') != 'none':
            is_bullish = 'bull' in micro.get('pattern', '')
            momentum_confirms = (is_bullish and momentum_score > 0.2) or (not is_bullish and momentum_score < -0.2)
            momentum_neutral = abs(momentum_score) < 0.1
            momentum_contradicts = (is_bullish and momentum_score < -0.2) or (not is_bullish and momentum_score > 0.2)

            if momentum_confirms and avg_confidence >= 70:
                strength = OrderFlowStrength.STRONG
                signal = OrderFlowSignal.CONTINUATION_BULLISH if is_bullish else OrderFlowSignal.CONTINUATION_BEARISH
            elif momentum_neutral or avg_confidence >= 60:
                strength = OrderFlowStrength.MODERATE
                signal = OrderFlowSignal.CONTINUATION_BULLISH if is_bullish else OrderFlowSignal.CONTINUATION_BEARISH
            elif momentum_contradicts:
                strength = OrderFlowStrength.WEAK
                # Distinguish between true reversal pressure vs. pullback
                if abs(momentum_score) > 0.5:
                    # Strongly opposing momentum → treat as reversal risk
                    signal = OrderFlowSignal.REVERSAL_BEARISH if is_bullish else OrderFlowSignal.REVERSAL_BULLISH
                else:
                    # Mildly opposing momentum with strong microstructure pattern
                    # → treat as trend pullback, not range chop
                    signal = OrderFlowSignal.BIAS_BULLISH if is_bullish else OrderFlowSignal.BIAS_BEARISH
            else:
                strength = OrderFlowStrength.MODERATE
                signal = OrderFlowSignal.CONTINUATION_BULLISH if is_bullish else OrderFlowSignal.CONTINUATION_BEARISH

            return BaseFlowAnalysisResult.from_enums(
                pattern=OrderFlowPattern.MICROSTRUCTURE_BULLISH if is_bullish else OrderFlowPattern.MICROSTRUCTURE_BEARISH,
                psychology=OrderFlowPsychology.BUYERS_CONTROL if is_bullish else OrderFlowPsychology.SELLERS_CONTROL,
                signal=signal,
                direction=OrderFlowDirection.BULLISH if is_bullish else OrderFlowDirection.BEARISH,
                strength=self._adjust_strength_by_confidence(strength, avg_confidence),
                micro_confidence=micro_confidence,
                absorption_type=absorption_type,
                absorption_strength=absorption_strength,
                divergence_type=divergence_type,
                divergence_strength=divergence_strength,
                delta_confidence=avg_confidence,
                momentum_score=momentum_score,
                volume_profile=volume_profile,
                order_flow_imbalance=order_flow_imbalance
            )

        # 2) Absorption
        if absorption_type in ('buying_absorption', 'selling_absorption') and absorption_strength >= 60:
            is_buying = absorption_type == 'buying_absorption'
            momentum_opposes = (is_buying and momentum_score < -0.3) or (not is_buying and momentum_score > 0.3)

            if momentum_opposes and avg_confidence >= 65:
                signal = OrderFlowSignal.REVERSAL_BULLISH if is_buying else OrderFlowSignal.REVERSAL_BEARISH
                strength = OrderFlowStrength.STRONG
                psychology = OrderFlowPsychology.ABSORPTION_BUYERS if is_buying else OrderFlowPsychology.ABSORPTION_SELLERS
            else:
                signal = OrderFlowSignal.ABSORPTION_BULLISH if is_buying else OrderFlowSignal.ABSORPTION_BEARISH
                strength = self._determine_absorption_strength(absorption_strength, momentum_score, avg_confidence)
                psychology = OrderFlowPsychology.ABSORPTION_BUYERS if is_buying else OrderFlowPsychology.ABSORPTION_SELLERS

            if order_flow_imbalance and order_flow_imbalance['type'] == 'extreme':
                if (is_buying and order_flow_imbalance['direction'] == 'sell') or \
                        ((not is_buying) and order_flow_imbalance['direction'] == 'buy'):
                    strength = OrderFlowStrength.WEAK
                    signal = OrderFlowSignal.RANGE_BOUND

            return BaseFlowAnalysisResult.from_enums(
                pattern=OrderFlowPattern.BUYING_ABSORPTION if is_buying else OrderFlowPattern.SELLING_ABSORPTION,
                psychology=psychology,
                signal=signal,
                direction=OrderFlowDirection.BULLISH if is_buying else OrderFlowDirection.BEARISH,
                strength=self._adjust_strength_by_confidence(strength, avg_confidence),
                micro_confidence=micro_confidence,
                absorption_type=absorption_type,
                absorption_strength=absorption_strength,
                divergence_type=divergence_type,
                divergence_strength=divergence_strength,
                delta_confidence=avg_confidence,
                momentum_score=momentum_score,
                volume_profile=volume_profile,
                order_flow_imbalance=order_flow_imbalance
            )

        # 3) Divergence
        if divergence_type in ('bullish_divergence', 'bearish_divergence') and divergence_strength >= 50:
            is_bullish = divergence_type == 'bullish_divergence'
            momentum_turning = (is_bullish and momentum_score > -0.1) or ((not is_bullish) and momentum_score < 0.1)
            if momentum_turning and avg_confidence >= 65:
                signal = OrderFlowSignal.REVERSAL_BULLISH if is_bullish else OrderFlowSignal.REVERSAL_BEARISH
                strength = OrderFlowStrength.STRONG if divergence_strength >= 70 else OrderFlowStrength.MODERATE
            else:
                signal = OrderFlowSignal.BIAS_BULLISH if is_bullish else OrderFlowSignal.BIAS_BEARISH
                strength = OrderFlowStrength.MODERATE if divergence_strength >= 60 else OrderFlowStrength.WEAK

            return BaseFlowAnalysisResult.from_enums(
                pattern=OrderFlowPattern.BULLISH_DIVERGENCE if is_bullish else OrderFlowPattern.BEARISH_DIVERGENCE,
                psychology=OrderFlowPsychology.BUYERS_CONTROL if is_bullish else OrderFlowPsychology.SELLERS_CONTROL,
                signal=signal,
                direction=OrderFlowDirection.BULLISH if is_bullish else OrderFlowDirection.BEARISH,
                strength=self._adjust_strength_by_confidence(strength, avg_confidence),
                micro_confidence=micro_confidence,
                absorption_type=absorption_type,
                absorption_strength=absorption_strength,
                divergence_type=divergence_type,
                divergence_strength=divergence_strength,
                delta_confidence=avg_confidence,
                momentum_score=momentum_score,
                volume_profile=volume_profile,
                order_flow_imbalance=order_flow_imbalance
            )

        # 4) Momentum-dominant
        if abs(momentum_score) > 0.5 and avg_confidence >= 60:
            is_bullish = momentum_score > 0
            delta_aligned = (is_bullish and weighted_delta_recent > 0) or (
                        (not is_bullish) and weighted_delta_recent < 0)
            if delta_aligned:
                signal = OrderFlowSignal.CONTINUATION_BULLISH if is_bullish else OrderFlowSignal.CONTINUATION_BEARISH
                strength = OrderFlowStrength.STRONG
            else:
                signal = OrderFlowSignal.BIAS_BULLISH if is_bullish else OrderFlowSignal.BIAS_BEARISH
                strength = OrderFlowStrength.MODERATE

            return BaseFlowAnalysisResult.from_enums(
                pattern=OrderFlowPattern.POSITIVE_DELTA if is_bullish else OrderFlowPattern.NEGATIVE_DELTA,
                psychology=OrderFlowPsychology.BUYERS_CONTROL if is_bullish else OrderFlowPsychology.SELLERS_CONTROL,
                signal=signal,
                direction=OrderFlowDirection.BULLISH if is_bullish else OrderFlowDirection.BEARISH,
                strength=self._adjust_strength_by_confidence(strength, avg_confidence),
                micro_confidence=micro_confidence,
                absorption_type=absorption_type,
                absorption_strength=absorption_strength,
                divergence_type=divergence_type,
                divergence_strength=divergence_strength,
                delta_confidence=avg_confidence,
                momentum_score=momentum_score,
                volume_profile=volume_profile,
                order_flow_imbalance=order_flow_imbalance
            )

        # 5) Delta regime (fallback)
        if weighted_delta_recent > 0 and avg_bp_recent > self.cfg.buying_pressure_bull:
            strength = OrderFlowStrength.MODERATE if avg_confidence >= 60 else OrderFlowStrength.WEAK
            return BaseFlowAnalysisResult.from_enums(
                pattern=OrderFlowPattern.POSITIVE_DELTA,
                psychology=OrderFlowPsychology.BUYERS_CONTROL,
                signal=OrderFlowSignal.BIAS_BULLISH,
                direction=OrderFlowDirection.BULLISH,
                strength=strength,
                micro_confidence=micro_confidence,
                absorption_type=absorption_type,
                absorption_strength=absorption_strength,
                divergence_type=divergence_type,
                divergence_strength=divergence_strength,
                delta_confidence=avg_confidence,
                momentum_score=momentum_score,
                volume_profile=volume_profile,
                order_flow_imbalance=order_flow_imbalance
            )
        elif weighted_delta_recent < 0 and avg_bp_recent < self.cfg.buying_pressure_bear:
            strength = OrderFlowStrength.MODERATE if avg_confidence >= 60 else OrderFlowStrength.WEAK
            return BaseFlowAnalysisResult.from_enums(
                pattern=OrderFlowPattern.NEGATIVE_DELTA,
                psychology=OrderFlowPsychology.SELLERS_CONTROL,
                signal=OrderFlowSignal.BIAS_BEARISH,
                direction=OrderFlowDirection.BEARISH,
                strength=strength,
                micro_confidence=micro_confidence,
                absorption_type=absorption_type,
                absorption_strength=absorption_strength,
                divergence_type=divergence_type,
                divergence_strength=divergence_strength,
                delta_confidence=avg_confidence,
                momentum_score=momentum_score,
                volume_profile=volume_profile,
                order_flow_imbalance=order_flow_imbalance
            )

        # 6) Neutral
        else:
            if volume_profile and volume_profile.get('type') == 'balanced':
                signal = OrderFlowSignal.RANGE_BOUND
                psychology = OrderFlowPsychology.BALANCED
            elif abs(momentum_score) < 0.1 and abs(weighted_delta_recent) < (candles[-1].volume or 0) * 0.1:
                signal = OrderFlowSignal.RANGE_BOUND
                psychology = OrderFlowPsychology.INDECISION
            else:
                signal = OrderFlowSignal.RANGE_BOUND
                psychology = OrderFlowPsychology.BALANCED

            return BaseFlowAnalysisResult.from_enums(
                pattern=OrderFlowPattern.NEUTRAL,
                psychology=psychology,
                signal=signal,
                direction=OrderFlowDirection.NEUTRAL,
                strength=OrderFlowStrength.WEAK,
                micro_confidence=micro_confidence,
                absorption_type=absorption_type,
                absorption_strength=absorption_strength,
                divergence_type=divergence_type,
                divergence_strength=divergence_strength,
                delta_confidence=avg_confidence,
                momentum_score=momentum_score,
                volume_profile=volume_profile,
                order_flow_imbalance=order_flow_imbalance
            )

    # -------- helpers for analysis --------
    def _insufficient_data_result(self) -> BaseFlowAnalysisResult:
        return BaseFlowAnalysisResult.from_enums(
            pattern=OrderFlowPattern.INVALID,
            psychology=OrderFlowPsychology.INSUFFICIENT_DATA,
            signal=OrderFlowSignal.INSUFFICIENT_DATA,
            direction=OrderFlowDirection.NEUTRAL,
            strength=OrderFlowStrength.WEAK,
            micro_confidence=0,
            absorption_type='none',
            absorption_strength=0,
            divergence_type='none',
            divergence_strength=0
        )

    def _low_confidence_result(self, confidence: float) -> BaseFlowAnalysisResult:
        return BaseFlowAnalysisResult.from_enums(
            pattern=OrderFlowPattern.NEUTRAL,
            psychology=OrderFlowPsychology.INDECISION,
            signal=OrderFlowSignal.INSUFFICIENT_DATA,
            direction=OrderFlowDirection.NEUTRAL,
            strength=OrderFlowStrength.WEAK,
            micro_confidence=0,
            absorption_type='low_confidence',
            absorption_strength=int(confidence),
            divergence_type='none',
            divergence_strength=0
        )

    def _determine_absorption_strength(self, absorption_strength: int, momentum_score: float,
                                       confidence: float) -> OrderFlowStrength:
        score = absorption_strength
        if abs(momentum_score) > 0.3: score += 20
        if confidence >= 70: score += 10
        if score >= 80:
            return OrderFlowStrength.STRONG
        elif score >= 60:
            return OrderFlowStrength.MODERATE
        else:
            return OrderFlowStrength.WEAK

    def _adjust_strength_by_confidence(self, base_strength: OrderFlowStrength, confidence: float) -> OrderFlowStrength:
        if confidence >= 75:
            return base_strength
        elif confidence >= 60:
            if base_strength == OrderFlowStrength.STRONG: return OrderFlowStrength.MODERATE
            return base_strength
        else:
            if base_strength == OrderFlowStrength.STRONG:
                return OrderFlowStrength.MODERATE
            elif base_strength == OrderFlowStrength.MODERATE:
                return OrderFlowStrength.WEAK
            return OrderFlowStrength.WEAK

    # -------- scoring & trade construction --------
    def _is_volume_expanding(self, candles: List[Candle], window: int = 3) -> bool:
        if len(candles) < window: return False
        recent = candles[-window:]
        volumes = [c.volume or 0 for c in recent]
        return self._linreg_slope(volumes) > 0

    def _is_price_confirming(self, candles: List[Candle], direction: str) -> bool:
        if len(candles) < 2: return False
        return (candles[-1].close > candles[-2].close) if direction == 'bullish' else (
                    candles[-1].close < candles[-2].close)

    def _vwap_band_refs(self, c):
        """
        Returns (mid, +1σ, -1σ, +2σ, -2σ) from a candle.
        Supports either explicit band fields or a vwap_std fallback.
        """
        mid = c.vwap
        if mid is None:
            return None
        if c.vwap_upper is None or c.vwap_lower is None:
            return None

        # Try explicit bands first
        u1 = c.vwap_upper
        l1 = c.vwap_lower
        u2 = u1 + (u1 - mid)
        l2 = l1 - (mid - l1)

        if all(x is not None for x in (u1, l1, u2, l2)):
            return mid, u1, l1, u2, l2

        return None  # no bands available

    def _classify_close_vs_vwap(self, candle) -> Dict[str, str]:
        """
        Bucket the candle close relative to VWAP bands.
        Returns:
          {
            'bucket': 'inside_1s'|'between_1s_2s_above'|'between_1s_2s_below'|
                      'above_2s'|'below_2s'|'at_vwap'|'no_bands',
            'z_hint': '0..1'|'1..2'|'>2'|'n/a'
          }
        """
        bands = self._vwap_band_refs(candle)
        if not bands:
            return {'bucket': 'no_bands', 'z_hint': 'n/a'}

        mid, u1, l1, u2, l2 = bands
        px = candle.close
        eps = 1e-8

        if abs(px - mid) <= eps:
            return {'bucket': 'at_vwap', 'z_hint': '0'}

        # Above side
        if px > mid:
            if px <= u1 + eps:
                return {'bucket': 'inside_1s', 'z_hint': '0..1'}
            elif px <= u1 + ((u2 - u1) * 0.75) + eps:
                return {'bucket': 'between_1s_2s_above', 'z_hint': '1..2'}
            else:
                return {'bucket': 'above_2s', 'z_hint': '>2'}

        # Below side
        if px >= l1 - eps:
            return {'bucket': 'inside_1s', 'z_hint': '0..1'}
        elif px >= l1 - ((l1 - l2) * 0.75) - eps:
            return {'bucket': 'between_1s_2s_below', 'z_hint': '1..2'}
        else:
            return {'bucket': 'below_2s', 'z_hint': '>2'}

    def _score_microstructure_pattern(self, pattern: str, confidence: int) -> Dict[str, float]:
        conf_factor = confidence / 100.0

        # Special handling for inside bar after spring/upthrust
        if 'inside_bar_bullish_after_spring' in pattern:
            # Very high long score for this specific setup
            return {'long': 90 * conf_factor, 'short': 5}
        elif 'inside_bar_bearish_after_upthrust' in pattern:
            return {'long': 5, 'short': 90 * conf_factor}

        # Two-bar continuation patterns (strong directional signals)
        elif 'two_bar_bull_continuation' in pattern:
            # Strong bullish signal - two consecutive bull bars
            return {'long': 80 * conf_factor, 'short': 10}
        elif 'two_bar_bear_continuation' in pattern:
            # Strong bearish signal - two consecutive bear bars
            return {'long': 10, 'short': 80 * conf_factor}

        # General microstructure patterns
        elif 'microstructure_bullish' in pattern:
            return {'long': 85 * conf_factor, 'short': 10}
        elif 'microstructure_bearish' in pattern:
            return {'long': 10, 'short': 85 * conf_factor}
        else:
            return {'long': 50, 'short': 50}

    def _score_absorption_pattern(self, absorption_type: str, strength: int, candles: List[Candle]) -> Dict[str, float]:
        strength_factor = strength / 100.0
        if absorption_type == 'buying_absorption':
            vol_expanding = self._is_volume_expanding(candles)
            base = 75 if vol_expanding else 65
            return {'long': base * strength_factor, 'short': 15}
        elif absorption_type == 'selling_absorption':
            vol_expanding = self._is_volume_expanding(candles)
            base = 75 if vol_expanding else 65
            return {'long': 15, 'short': base * strength_factor}
        elif absorption_type == 'neutral_absorption':
            return {'long': 35 * strength_factor, 'short': 35 * strength_factor}
        else:
            return {'long': 50, 'short': 50}

    def _score_divergence_pattern(self, divergence_type: str, strength: int, candles: List[Candle]) -> Dict[str, float]:
        strength_factor = strength / 100.0
        if divergence_type == 'bullish_divergence':
            confirming = self._is_price_confirming(candles, 'bullish')
            base = 70 if confirming else 55
            return {'long': base * strength_factor, 'short': 20}
        elif divergence_type == 'bearish_divergence':
            confirming = self._is_price_confirming(candles, 'bearish')
            base = 70 if confirming else 55
            return {'long': 20, 'short': base * strength_factor}
        else:
            return {'long': 50, 'short': 50}

    def _score_momentum_pattern(self, momentum_score: float, candles: List[Candle]) -> Dict[str, float]:
        """
        Momentum scoring aligned to tanh-scaled momentum in [-1, 1].

        - Neutral baseline: 40/40
        - Strong momentum can push favored side up to ~95 and the other down to ~5
        - Acceleration nudges scores in the same/opposite direction as momentum
        """
        # Neutral fallback
        if momentum_score == 0.0:
            return {'long': 40.0, 'short': 40.0}

        abs_m = min(1.0, max(0.0, abs(momentum_score)))  # 0..1
        dir_sign = 1.0 if momentum_score > 0 else -1.0

        # Acceleration in [-2, 2] (difference of two tanh-scaled momenta); squash a bit
        accel = self._calculate_momentum_acceleration(candles)
        accel_effect = math.tanh(accel)  # ~[-0.96, 0.96]

        # Base mapping: push favored side from 40 -> up to 95; other side from 40 -> down to ~5
        # (linear in |momentum|; gentle but decisive)
        if dir_sign > 0:
            long_score = 40.0 + 55.0 * abs_m  # 40..95
            short_score = 40.0 - 35.0 * abs_m  # 40..5
        else:
            long_score = 40.0 - 35.0 * abs_m  # 40..5
            short_score = 40.0 + 55.0 * abs_m  # 40..95

        # Acceleration: if momentum is rising in the same direction, nudge favored side.
        # Scale by |momentum| so tiny momentum doesn't overreact to accel.
        # +/- up to ~6 points (0.12 * 50) at extremes.
        accel_nudge = 6.0 * abs_m * (
            1.0 if accel_effect * dir_sign > 0 else -1.0 if accel_effect * dir_sign < 0 else 0.0)
        if dir_sign > 0:
            long_score += accel_nudge
            short_score -= accel_nudge * 0.6  # smaller opposite-side adjustment to avoid overpunish
        else:
            short_score += accel_nudge
            long_score -= accel_nudge * 0.6

        # Clamp to sane bounds
        long_score = float(min(95.0, max(5.0, long_score)))
        short_score = float(min(95.0, max(5.0, short_score)))

        return {'long': long_score, 'short': short_score}

    def _score_delta_regime(self, candles: List[Candle]) -> Dict[str, float]:
        if len(candles) < 6:
            return {'long': 30.0, 'short': 30.0}
        last = candles[-1]
        cum_delta = last.cum_delta_session if last.cum_delta_session is not None else (last.cum_delta or 0.0)
        norm_delta = (cum_delta or 0.0) / max((last.volume or 1.0), 1.0)
        delta_trend = self._calculate_delta_trend(
            candles[-self.cfg.delta_trend_lookback:] if len(candles) >= self.cfg.delta_trend_lookback else candles)
        if (cum_delta or 0.0) > 0:
            base = min(60.0, abs(norm_delta) * 30.0)
            if delta_trend > 0: base *= 1.3
            return {'long': min(75.0, base), 'short': 15.0}
        elif (cum_delta or 0.0) < 0:  # fixed
            base = min(60.0, abs(norm_delta) * 30.0)
            if delta_trend < 0: base *= 1.3
            return {'long': 15.0, 'short': min(75.0, base)}
        else:
            return {'long': 35.0, 'short': 35.0}

    def _score_vwap_band_context(self, candles: List) -> Dict[str, float]:
        """
        Score long/short (0..100) from where the last close sits vs VWAP bands,
        with small trend-aware nudges using VWAP slope.
        """

        if not candles:
            return {'long': 30.0, 'short': 30.0}
        last = candles[-1]
        session_date = last.timestamp.date()
        recent = [c for c in candles if c.timestamp.date() == session_date]
        if len(recent) <= 5:
            return {'long': 30.0, 'short': 30.0}

        bands = self._vwap_band_refs(last)
        if not bands:
            return {'long': 30.0, 'short': 30.0}

        mid, u1, l1, u2, l2 = bands
        px = last.close
        eps = 1e-8

        # Baseline mapping by bucket
        bucket = self._classify_close_vs_vwap(last)['bucket']
        BASE = 35.0
        long_score = short_score = BASE

        if bucket == 'inside_1s' or bucket == 'at_vwap':
            long_score, short_score = 35.0, 35.0
        elif bucket == 'between_1s_2s_above':
            long_score, short_score = 45.0, 25.0
        elif bucket == 'between_1s_2s_below':
            long_score, short_score = 25.0, 45.0
        elif bucket == 'above_2s':
            # extreme: prefer fade unless strong trend
            long_score, short_score = 25.0, 50.0
        elif bucket == 'below_2s':
            long_score, short_score = 50.0, 25.0
        else:
            long_score, short_score = 30.0, 30.0

        # Trend nudge: VWAP slope from last 5 candles
        slope = None
        vwaps = [c.vwap for c in candles[-5:] if c.vwap is not None]
        if len(vwaps) >= 2:
            slope = vwaps[-1] - vwaps[0]

        if slope is not None:
            # If slope up, boost longs and temper short fades; mirror if down
            if slope > 0:
                long_score += 5.0
                short_score -= 5.0
                # But if we're >2σ above, don't over-bull — cap the nudge
                if bucket == 'above_2s':
                    long_score -= 3.0  # still stretched
            elif slope < 0:
                long_score -= 5.0
                short_score += 5.0
                if bucket == 'below_2s':
                    short_score -= 3.0  # stretched even if trend down → expect bounces

        # Clamp
        clamp = lambda x: float(max(0.0, min(100.0, x)))
        return {'long': clamp(long_score), 'short': clamp(short_score)}

    def _score_volume_profile_pattern(self, candles: List[Candle]) -> Dict[str, float]:
        # if USE_GPTED_VP_ANALYSIS :
        #     return self._score_volume_profile_pattern_v2(candles)
        # else:
        return self._score_volume_profile_pattern_v1(candles)

    def _score_volume_profile_pattern_v1(self, candles: List[Candle]) -> Dict[str, float]:
        profile = self._analyze_volume_profile(candles)
        if not profile:
            return {'long': 30.0, 'short': 30.0}
        if profile.get('type') == 'bullish':
            ratio = profile.get('ratio', 1.0)
            score = min(60.0, ratio * 25.0)
            return {'long': score, 'short': 20.0}
        elif profile.get('type') == 'bearish':
            r = profile.get('ratio', 1.0)
            ratio = 1.0 / r if r > 0 else 1.0
            score = min(60.0, ratio * 25.0)
            return {'long': 20.0, 'short': score}
        else:
            return {'long': 35.0, 'short': 35.0}

    def _score_market_structure(self, candles: List[Candle]) -> Dict[str, float]:
        if len(candles) < 10:
            return {'long': 30.0, 'short': 30.0}
        trend = self._identify_trend(candles)
        at_support = self._is_at_support(candles)
        at_resistance = self._is_at_resistance(candles)

        if trend == 'up':
            base_long, base_short = 55.0, 25.0
            if at_support:
                base_long += 10.0
            elif at_resistance:
                base_short += 10.0
        elif trend == 'down':
            base_long, base_short = 25.0, 55.0
            if at_resistance:
                base_short += 10.0
            elif at_support:
                base_long += 10.0
        else:
            base_long, base_short = 40.0, 40.0
            if at_support:
                base_long += 15.0
            elif at_resistance:
                base_short += 15.0
        return {'long': base_long, 'short': base_short}

    def _calculate_confluence_multiplier(self, components: Dict[str, Dict[str, float]]) -> Dict[str, float]:
        strong_long = sum(1 for comp in components.values() if comp['long'] > 60.0)
        strong_short = sum(1 for comp in components.values() if comp['short'] > 60.0)
        opposing_long = sum(1 for comp in components.values() if comp['short'] > comp['long'] + 20.0)
        opposing_short = sum(1 for comp in components.values() if comp['long'] > comp['short'] + 20.0)

        long_mult = 1.0
        short_mult = 1.0
        if strong_long >= 4:
            long_mult = 1.15
        elif strong_long >= 3:
            long_mult = 1.08
        if strong_short >= 4:
            short_mult = 1.15
        elif strong_short >= 3:
            short_mult = 1.08
        if opposing_long >= 2: long_mult *= 0.85
        if opposing_short >= 2: short_mult *= 0.85
        return {'long': long_mult, 'short': short_mult}

    def _calculate_session_adjustment(self, candles: List[Candle]) -> float:
        if not candles:
            return 1.0
        last = candles[-1]
        if last.in_rth is False:
            return 0.75
        tf = getattr(last, 'timeframe', 15) or 15
        early_session_bars = 45 // tf  # 120 min = 2 hours
        mid_session_bars = 120 // tf  # 120 min = 2 hours
        lunch_session_bars = 240 // tf
        if last.session_index is not None:
            if last.session_index < early_session_bars:
                return 0.85
            elif mid_session_bars <= last.session_index <= lunch_session_bars:
                return 0.8
            elif last.session_index > lunch_session_bars:
                return 0.90
            return 1.0

    def _calculate_volatility_adjustment(self, candles: List[Candle]) -> float:
        if len(candles) < 6:
            return 1.0
        last = candles[-1]
        rva = last.range_vs_atr
        if rva is not None:
            if rva > 2.0:
                return 0.75
            elif rva < 0.5:
                return 0.85
        return 1.0

    def _calculate_base_confidence(self, delta_confidence: float, long_score: float,
                                   short_score: float, components: Dict[str, Dict[str, float]]) -> float:
        """
        Calculate overall trade confidence based on multiple factors:
        - Base delta confidence
        - Score differential magnitude
        - Component agreement/confluence
        - Signal clarity

        Returns confidence value between 0 and 100.
        """
        base_conf = delta_confidence

        # 1. Score Differential Bonus/Penalty
        diff = abs(long_score - short_score)
        max_score = max(long_score, short_score)

        # Consider both absolute difference and relative strength
        if diff > 50 and max_score > 70:
            diff_bonus = 20  # Very strong directional bias
        elif diff > 40 and max_score > 60:
            diff_bonus = 15  # Strong directional bias
        elif diff > 30 and max_score > 50:
            diff_bonus = 10  # Clear directional bias
        elif diff > 20:
            diff_bonus = 5  # Moderate directional bias
        elif diff > 15:
            diff_bonus = 2  # Weak but present bias
        elif diff > 10:
            diff_bonus = 0  # Minimal bias, neutral
        else:
            diff_bonus = -10  # Too close to call, penalize heavily

        # 2. Component Agreement Analysis
        primary_direction = "long" if long_score > short_score else "short"

        # Count strongly agreeing components (not just any agreement)
        strong_agreements = 0
        weak_agreements = 0
        conflicts = 0

        for name, comp in components.items():
            comp_diff = abs(comp['long'] - comp['short'])

            if comp_diff < 3:  # Component is neutral/unclear
                continue

            comp_direction = "long" if comp['long'] > comp['short'] else "short"

            if comp_direction == primary_direction:
                if comp_diff > 30:  # Strong agreement
                    strong_agreements += 1
                else:  # Weak agreement
                    weak_agreements += 1
            else:
                if comp_diff > 30:  # Strong conflict
                    conflicts += 2  # Weight conflicts more heavily
                else:  # Weak conflict
                    conflicts += 1

        # Calculate agreement bonus/penalty
        total_agreements = strong_agreements + (weak_agreements * 0.5)

        if strong_agreements >= 5:
            agreement_bonus = 15  # Exceptional confluence
        elif strong_agreements >= 3 and conflicts <= 1:
            agreement_bonus = 10  # Strong confluence
        elif total_agreements >= 4 and conflicts <= 2:
            agreement_bonus = 5  # Good confluence
        elif total_agreements >= 2.5 and conflicts <= 3:
            agreement_bonus = 0  # Mixed signals
        else:
            agreement_bonus = -10 * (1 + conflicts * 0.2)  # Penalize based on conflicts

        # 3. Signal Clarity Bonus (ratio between scores)
        if long_score > 0 and short_score > 0:
            ratio = max_score / min(long_score, short_score)
            if ratio > 5:
                clarity_bonus = 10  # Very clear signal
            elif ratio > 3:
                clarity_bonus = 5  # Clear signal
            elif ratio > 2:
                clarity_bonus = 2  # Decent clarity
            else:
                clarity_bonus = 0  # Poor clarity
        else:
            clarity_bonus = 5 if max_score > 60 else 0  # One-sided signal

        # 4. Calculate final confidence with weighted factors
        total_adjustment = (
                diff_bonus * 1.0 +  # Full weight on score differential
                agreement_bonus * 1.2 +  # Higher weight on confluence
                clarity_bonus * 0.8  # Lower weight on clarity
        )

        # Apply adjustments with dampening for extreme values
        if total_adjustment > 20:
            total_adjustment = 20 + (total_adjustment - 20) * 0.5  # Dampen large bonuses
        elif total_adjustment < -20:
            total_adjustment = -20 + (total_adjustment + 20) * 0.5  # Dampen large penalties

        final_confidence = base_conf + total_adjustment

        # Ensure reasonable bounds with some buffer
        # Don't allow confidence above 95 unless base was already very high
        if final_confidence > 95 and base_conf < 85:
            final_confidence = 95

        return min(100.0, max(0.0, final_confidence))

    def _determine_signal_strength(
            self,
            long_score: float,
            short_score: float,
            confidence: float,
            components: Optional[Dict[str, Dict[str, float]]] = None,
    ) -> Tuple[SignalStrength, str]:
        """
        Signal strength based on:
          - edge (abs diff)
          - absolute side score
          - confidence
          - optional confluence (#components agreeing with direction)
        """
        diff = abs(long_score - short_score)
        max_score = max(long_score, short_score)
        min_score = min(long_score, short_score)

        # Primary direction
        if max_score < 1e-9:
            return SignalStrength.NO_SIGNAL, "neutral"
        primary_direction = "long" if long_score > short_score else "short"
        side_score = long_score if primary_direction == "long" else short_score

        # Confluence: count components that agree with primary direction by a meaningful margin
        confluence = 0
        if components:
            for comp in components.values():
                cl = float(comp.get("long", 0.0))
                cs = float(comp.get("short", 0.0))
                if primary_direction == "long" and (cl - cs) >= 8:
                    confluence += 1
                elif primary_direction == "short" and (cs - cl) >= 8:
                    confluence += 1

        # Ratio helps avoid "close call" signals
        ratio = (max_score / (min_score or 1e-9)) if min_score > 0 else (999.0 if max_score > 0 else 1.0)

        # --- NO SIGNAL gates ---
        if confidence < 30 or max_score < 35 or diff < 6:
            return SignalStrength.NO_SIGNAL, "neutral"

        # --- VERY STRONG ---
        # Requires: high confidence + strong absolute side score + clear edge
        if (
                confidence >= 85
                and side_score >= 80
                and diff >= 35
                and ratio >= 2.8
                and confluence >= 4
        ):
            return SignalStrength.VERY_STRONG, primary_direction

        # --- STRONG ---
        if (
                (confidence >= 75 and side_score >= 70 and diff >= 25 and ratio >= 2.2)
                or (confidence >= 80 and side_score >= 75 and diff >= 20 and confluence >= 3)
        ):
            return SignalStrength.STRONG, primary_direction

        # --- MODERATE ---
        if (
                (confidence >= 60 and side_score >= 60 and diff >= 15)
                or (confidence >= 65 and diff >= 18)
                or (confidence >= 55 and side_score >= 65 and confluence >= 2)
        ):
            return SignalStrength.MODERATE, primary_direction

        # --- WEAK ---
        if confidence >= 45 and diff >= 6:
            return SignalStrength.WEAK, primary_direction

        return SignalStrength.NO_SIGNAL, "neutral"

    def _calculate_risk_metrics_for_trade(self, candles: List[Candle], direction: str,
                                          rr_steps: Tuple[float, ...] = (1.75, 2.0, 2.5)) -> Dict[str, Any]:
        if len(candles) < 3:
            return {'risk_reward': 1.0, 'stop_atr': 1.5, 'target_atr': 2.0}
        last = candles[-1]
        atr = last.atr or self._calculate_simple_atr(candles)
        if direction == "long":
            recent_low = min(c.low for c in candles[-3:])
            stop_distance = last.close - recent_low
        elif direction == "short":
            recent_high = max(c.high for c in candles[-3:])
            stop_distance = recent_high - last.close
        else:
            stop_distance = (atr or 0.0) * 1.5
        stop_atr = stop_distance / atr if atr and atr > 0 else 1.5

        ms = last.momentum_score or 0.0
        if abs(ms) > 0.75:
            target_multiplier = 2.5
        elif abs(ms) > 0.5:
            target_multiplier = 2.0
        else:
            target_multiplier = 1.75
        target_atr = stop_atr * target_multiplier

        return {
            'risk_reward': float(target_multiplier),
            'stop_atr': round(stop_atr, 2),
            'target_atr': round(target_atr, 2)
        }

    def _find_pivots(self, candles, left: int = 3, right: int = 3):
        """
        Return lists of pivot highs and pivot lows as (price, index) tuples.
        A pivot high at i is the highest high in [i-left, i+right]; similarly for pivot low.
        We require a full right window -> avoids peeking.
        """
        piv_hi, piv_lo = [], []
        n = len(candles)
        if n < left + right + 1:
            return piv_hi, piv_lo

        # Only evaluate indices with complete windows; exclude last 'right' bars
        for i in range(left, n - right):
            win = candles[i - left: i + right + 1]
            hi = max(x.high for x in win)
            lo = min(x.low for x in win)
            if candles[i].high == hi:
                # Require strictness to avoid flat multi-bar plateaus unless we sit at the edge
                if candles[i].high > max(x.high for x in win[:left]) and candles[i].high >= max(
                        x.high for x in win[-right:]):
                    piv_hi.append((candles[i].high, i))
            if candles[i].low == lo:
                if candles[i].low < min(x.low for x in win[:left]) and candles[i].low <= min(
                        x.low for x in win[-right:]):
                    piv_lo.append((candles[i].low, i))
        return piv_hi, piv_lo

    def _cluster_levels(self, levels, tol: float):
        """
        Simple 1D clustering: sort by price, merge neighbors within 'tol'.
        levels: list[(price, index, weight)], returns list of clusters: dict{'price','idxs','weights'}
        Representative price = weighted average by 'weight'.
        """
        if not levels:
            return []
        levels = sorted(levels, key=lambda x: x[0])
        clusters = []
        cur = [levels[0]]
        for p, i, w in levels[1:]:
            cp, ci, cw = cur[-1]
            if abs(p - cp) <= tol:
                cur.append((p, i, w))
            else:
                # close current cluster
                ps = sum(x[0] * x[2] for x in cur)
                ws = sum(x[2] for x in cur) or 1.0
                clusters.append({'price': ps / ws, 'idxs': [x[1] for x in cur], 'weights': [x[2] for x in cur]})
                cur = [(p, i, w)]
        # last one
        ps = sum(x[0] * x[2] for x in cur)
        ws = sum(x[2] for x in cur) or 1.0
        clusters.append({'price': ps / ws, 'idxs': [x[1] for x in cur], 'weights': [x[2] for x in cur]})
        return clusters

    def _score_clusters(self, clusters, last_idx: int, atr: float, decay: float = 0.985):
        """
        Score each cluster by:
          - touch count (more = stronger),
          - recency (exponential decay by distance in bars),
          - compactness (sum of weights).
        Returns clusters with 'score' added.
        """
        scored = []
        for cl in clusters:
            idxs = cl['idxs']
            wsum = sum(cl['weights'])  # touches with weight
            # recency boost: newer touches weigh more
            rec = sum(decay ** max(0, last_idx - j) for j in idxs)
            # normalize by typical scale to keep scores tame
            score = 0.7 * wsum + 0.3 * rec
            out = dict(cl)
            out['score'] = float(score)
            scored.append(out)
        # Sort strongest first
        scored.sort(key=lambda x: x['score'], reverse=True)
        return scored

    # -------------------------------------------------------------------------
    # MMR glue: HTF anchor (previous day MMR)  intraday tilt (flow/exhaustion)
    # -------------------------------------------------------------------------

    def combine_mmr(
            self,
            daily_mmr: Optional[MMR],
            intraday_mmr: Optional[MMR],
            exhaustion_score: float,
            flow_energy: float,
    ) -> MMRResult:
        """
        Combine daily anchor with intraday tilt.
        Returns regime + confidence for position sizing.
        """
        # Fallbacks
        if daily_mmr is None and intraday_mmr is None:
            return MMRResult(MMR.DEFENSIVE_CHOP_RISK, confidence=30, daily_aligned=False, size_multiplier=0.25)
        if daily_mmr is None:
            return MMRResult(intraday_mmr, confidence=50, daily_aligned=False, size_multiplier=0.5)
        if intraday_mmr is None:
            return MMRResult(daily_mmr, confidence=60, daily_aligned=False, size_multiplier=0.6)

        # 1) EXHAUSTION OVERRIDE
        if exhaustion_score >= 75:
            conf = min(95, 50 + exhaustion_score * 0.5)
            return MMRResult(MMR.EXHAUSTION_REVERSE_PRONE, confidence=conf, daily_aligned=False, size_multiplier=0.5)

        # 2) FULL AGREEMENT — high confidence
        if daily_mmr == intraday_mmr:
            conf = 70 + (flow_energy - 50) * 0.4  # 70-90 range
            return MMRResult(daily_mmr, confidence=min(95, conf), daily_aligned=True, size_multiplier=1.0)

        # 3) MOMENTUM AGREEMENT (same direction)
        if daily_mmr == MMR.MOMENTUM_UP and intraday_mmr == MMR.MOMENTUM_UP:
            return MMRResult(MMR.MOMENTUM_UP, confidence=90, daily_aligned=True, size_multiplier=1.0)
        if daily_mmr == MMR.MOMENTUM_DOWN and intraday_mmr == MMR.MOMENTUM_DOWN:
            return MMRResult(MMR.MOMENTUM_DOWN, confidence=90, daily_aligned=True, size_multiplier=1.0)

        # 4) CONFLICT — momentum directions oppose
        if (daily_mmr == MMR.MOMENTUM_UP and intraday_mmr == MMR.MOMENTUM_DOWN) or \
                (daily_mmr == MMR.MOMENTUM_DOWN and intraday_mmr == MMR.MOMENTUM_UP):
            return MMRResult(MMR.DEFENSIVE_CHOP_RISK, confidence=75, daily_aligned=False, size_multiplier=0.25)

        # 5) INTRADAY UPGRADE — daily flat, intraday sees momentum
        if daily_mmr == MMR.ROTATION_OR_BALANCE and self._is_momentum(intraday_mmr):
            if flow_energy >= 65:
                conf = 50 + (flow_energy - 65) * 1.0  # 50-85 range
                return MMRResult(intraday_mmr, confidence=min(85, conf), daily_aligned=False, size_multiplier=0.7)
            return MMRResult(MMR.ROTATION_OR_BALANCE, confidence=55, daily_aligned=True, size_multiplier=0.5)

        # 6) INTRADAY DOWNGRADE — daily momentum, intraday weak
        if self._is_momentum(daily_mmr):
            if intraday_mmr == MMR.DEFENSIVE_CHOP_RISK:
                return MMRResult(MMR.ROTATION_OR_BALANCE, confidence=60, daily_aligned=False, size_multiplier=0.4)
            if flow_energy < 40:
                return MMRResult(MMR.ROTATION_OR_BALANCE, confidence=55, daily_aligned=False, size_multiplier=0.4)
            # Keep daily, reduced confidence
            conf = 60 + (flow_energy - 40) * 0.5
            return MMRResult(daily_mmr, confidence=min(80, conf), daily_aligned=False, size_multiplier=0.75)

        # 7) DAILY DEFENSIVE
        if daily_mmr == MMR.DEFENSIVE_CHOP_RISK:
            if intraday_mmr == MMR.EXHAUSTION_REVERSE_PRONE:
                return MMRResult(MMR.EXHAUSTION_REVERSE_PRONE, confidence=65, daily_aligned=False, size_multiplier=0.5)
            return MMRResult(MMR.DEFENSIVE_CHOP_RISK, confidence=70, daily_aligned=True, size_multiplier=0.25)

        # 8) DEFAULT
        return MMRResult(daily_mmr, confidence=60, daily_aligned=False, size_multiplier=0.6)

    def _is_momentum(self, mmr: MMR) -> bool:
        return mmr in (MMR.MOMENTUM_UP, MMR.MOMENTUM_DOWN)

    def _string_to_vwap_bucket(self, bucket_str: str) -> VWAPBucket:
        """Convert bucket string to VWAPBucket enum."""
        mapping = {
            "at_vwap": VWAPBucket.AT_VWAP,
            "inside_1s": VWAPBucket.INSIDE_1S,
            "between_1s_2s_above": VWAPBucket.BETWEEN_1S_2S_ABOVE,
            "between_1s_2s_below": VWAPBucket.BETWEEN_1S_2S_BELOW,
            "above_2s": VWAPBucket.ABOVE_2S,
            "below_2s": VWAPBucket.BELOW_2S,
            "no_bands": VWAPBucket.NO_BANDS,
        }
        return mapping.get(bucket_str, VWAPBucket.NO_BANDS)

    def analyze_order_flow_pattern(self,
                                   flow_candles: List["Candle"],
                                   pattern_candles: Optional[List["Candle"]] = None,
                                   is_simulated: bool = False,
                                   ensure_enriched: str = "session",
                                   delta_type: str = "composite",
                                   min_confidence: float = 50.0,
                                   include_patterns: bool = True) -> OrderFlowAnalysisResult:
        """
        Analyze order flow patterns with optional candlestick pattern overlay.

        Args:
            flow_candles: Enriched candles with order flow metrics (delta_proxy, vol_z_session, etc.)
            pattern_candles: Basic OHLCV candles for pattern detection. If None, uses flow_candles.
            is_simulated: Whether this is a backtest simulation
            ensure_enriched: Enrichment strategy ("session", "series", "none")
            delta_type: Delta calculation type ("composite", "vwap", "proxy", "range")
            min_confidence: Minimum confidence threshold
            include_patterns: Whether to include candlestick pattern analysis

        Returns:
            OrderFlowAnalysisResult with flow analysis and optional pattern overlay
        """
        # Use flow_candles for pattern analysis if pattern_candles not provided
        if pattern_candles is None:
            pattern_candles = flow_candles

        # Get base analysis from flow candles
        base_result = self.analyze_base_flow_pattern(
            flow_candles, is_simulated, ensure_enriched, delta_type, min_confidence
        )

        if not include_patterns:
            return self._wrap_base_result(base_result)

        # Analyze candlestick patterns using pattern_candles
        candlestick_context = self.pattern_analyzer.analyze_candlestick_context(pattern_candles)

        # Check pattern-order flow alignment
        pattern_alignment = self._check_pattern_orderflow_alignment(
            base_result, candlestick_context
        )

        # Adjust strength based on pattern confluence
        enhanced_strength = self.pattern_analyzer.enhance_strength_with_pattern(
            base_result.strength, candlestick_context, pattern_alignment
        )

        # Create enhanced result
        return OrderFlowAnalysisResult(
            pattern=base_result.pattern,
            psychology=base_result.psychology,
            signal=base_result.signal,
            direction=base_result.direction,
            strength=enhanced_strength,
            micro_confidence=base_result.micro_confidence,
            absorption_type=base_result.absorption_type,
            absorption_strength=base_result.absorption_strength,
            divergence_type=base_result.divergence_type,
            divergence_strength=base_result.divergence_strength,
            delta_confidence=base_result.delta_confidence,
            momentum_score=base_result.momentum_score,
            volume_profile=base_result.volume_profile,
            order_flow_imbalance=base_result.order_flow_imbalance,
            candlestick_pattern=candlestick_context.pattern_name,
            candlestick_strength=candlestick_context.pattern_strength.name,
            pattern_confidence=candlestick_context.confidence_score,
            pattern_order_flow_alignment=pattern_alignment
        )

    def _wrap_base_result(self, base_result: BaseFlowAnalysisResult) -> OrderFlowAnalysisResult:
        """Wrap base result in enhanced result"""
        return OrderFlowAnalysisResult(
            pattern=base_result.pattern,
            psychology=base_result.psychology,
            signal=base_result.signal,
            direction=base_result.direction,
            strength=base_result.strength,
            micro_confidence=base_result.micro_confidence,
            absorption_type=base_result.absorption_type,
            absorption_strength=base_result.absorption_strength,
            divergence_type=base_result.divergence_type,
            divergence_strength=base_result.divergence_strength,
            delta_confidence=base_result.delta_confidence,
            momentum_score=base_result.momentum_score,
            volume_profile=base_result.volume_profile,
            order_flow_imbalance=base_result.order_flow_imbalance
        )

    def _wrap_base_score(self, base_score: OFSBaseScore) -> OFSScore:
        """Wrap base trade score in enhanced score"""
        return OFSScore(
            entry_quality_score=base_score.entry_quality_score,
            long_score=base_score.long_score,
            short_score=base_score.short_score,
            net_score=base_score.net_score,
            confidence=base_score.confidence,
            components=base_score.components,
            signal_strength=base_score.signal_strength,
            entry_quality=base_score.entry_quality,
            risk_reward=base_score.risk_reward,
            primary_direction=base_score.primary_direction,
            position_size=base_score.position_size,
            entry_strategy=base_score.entry_strategy,
            stop_strategy=base_score.stop_strategy,
            target_strategy=base_score.target_strategy
        )

    def calculate_trade_score(self,
                              flow_candles: List["Candle"],
                              pattern_candles: Optional[List["Candle"]] = None,
                              analysis_result: Optional[BaseFlowAnalysisResult] = None,
                              include_patterns: bool = True,
                              daily_mmr: Optional[MMR] = None,
                              delta_type: str = "composite",
                              min_confidence: float = 50.0,
                              notes: Optional[List[str]] = None) -> OFSScore:
        """
        Calculate trade score with clean separation of flow and pattern analysis.

        Decision hierarchy (clean):
          FLOW → EXHAUSTION → INTRADAY MMR → PATTERN (confirmation)

        Args:
            flow_candles: Enriched candles with order flow metrics for:
                          - Flow state calculation
                          - Exhaustion scoring
                          - MMR classification
                          - Component scoring (microstructure, absorption, divergence, etc.)
            pattern_candles: Basic OHLCV candles for candlestick pattern detection.
                             If None, uses flow_candles.
            analysis_result: Pre-computed analysis result (optional)
            include_patterns: Whether to include candlestick pattern analysis
            daily_mmr: Previous-day (HTF) MMR anchor
            delta_type: Delta calculation type
            min_confidence: Minimum confidence threshold
            notes: List to append diagnostic notes

        Returns:
            OFSScore with full trade scoring and recommendations
        """
        import math

        def _clamp01(x: float) -> float:
            return min(100.0, max(0.0, float(x)))

        def _is_finite(x: float) -> bool:
            return not (x is None or isinstance(x, float) and (math.isnan(x) or math.isinf(x)))

        if notes is None:
            notes: List[str] = []

        # Use flow_candles for pattern if not provided separately
        if pattern_candles is None:
            pattern_candles = flow_candles

        # Get analysis result if not provided
        if analysis_result is None:
            analysis_result = self.analyze_order_flow_pattern(
                flow_candles=flow_candles,
                pattern_candles=pattern_candles,
                ensure_enriched="session",
                delta_type=delta_type,
                min_confidence=min_confidence,
                include_patterns=include_patterns
            )

        # Base components from flow_candles (all use enriched data)
        components: Dict[str, Dict[str, float]] = {
            'microstructure': self._score_microstructure_pattern(
                analysis_result.pattern, analysis_result.micro_confidence
            ),
            'absorption': self._score_absorption_pattern(
                analysis_result.absorption_type, analysis_result.absorption_strength, flow_candles
            ),
            'divergence': self._score_divergence_pattern(
                analysis_result.divergence_type, analysis_result.divergence_strength, flow_candles
            ),
            'momentum': self._score_momentum_pattern(
                analysis_result.momentum_score, flow_candles
            ),
            'delta_regime': self._score_delta_regime(flow_candles),
            'volume_profile': self._score_volume_profile_pattern(flow_candles),
            'market_structure': self._score_market_structure(flow_candles),
        }

        # 1) FLOW snapshot (pre-regime) - uses flow_candles
        flow = self._compute_flow_state(flow_candles, delta_type=delta_type, min_confidence=min_confidence)
        flow_candles[-1].flow_state = flow
        notes.append(f"[OFA] FLOW dir={flow.direction} energy={flow.energy:.0f} conf={flow.confidence:.0f} ")

        notes.append(f"[OFA] mom={flow.momentum:.2f} dTrend={flow.delta_trend:.2f}")

        # 2) EXHAUSTION - uses flow_candles
        exhaustion_score = self._compute_exhaustion_score(
            candles=flow_candles,
            flow_dir=flow.direction,
            momentum_score=flow.momentum,
            delta_trend=flow.delta_trend,
            divergence=self._divergence_dict(analysis_result),
            absorption=self._absorption_dict(analysis_result),
            order_flow_imbalance=getattr(analysis_result, "order_flow_imbalance", None),
        )
        flow_candles[-1].exhaustion_score = exhaustion_score
        notes.append(f"[OFA] exhaustion_score {exhaustion_score:.0f}")

        # 3) INTRADAY MMR (from flow+exhaustion) - uses flow_candles
        intraday_mmr = self.classify_intraday_mmr(
            candles=flow_candles,
            flow_dir=flow.direction,
            flow_energy=flow.energy,
            exhaustion_score=exhaustion_score
        )
        flow_candles[-1].intraday_mmr = intraday_mmr
        notes.append(f"[OFA] Intraday MMR {intraday_mmr.name}")

        # Combine previous-day MMR anchor + intraday tilt
        mmr_result = self.combine_mmr(
            daily_mmr=daily_mmr,
            intraday_mmr=intraday_mmr,
            exhaustion_score=exhaustion_score,
            flow_energy=flow.energy,
        )
        flow_candles[-1].effective_mmr = mmr_result.regime
        notes.append(f"[OFA] Effective MMR {mmr_result.regime.name}")

        # 4) PATTERN (confirmation only) - uses pattern_candles
        candlestick_context = None
        if include_patterns:
            candlestick_context = self.pattern_analyzer.analyze_candlestick_context(pattern_candles)
            components['candlestick'] = self.pattern_analyzer.score_pattern(candlestick_context)
            flow_candles[-1].candlestick_context = candlestick_context

            notes.append(
                f"[OFA] PAT {candlestick_context.pattern_name} {candlestick_context.pattern_strength.name} "
                f"conf={candlestick_context.confidence_score:.0f}"
                f"{' vol' if candlestick_context.with_volume else ''}"
                f"{' key' if candlestick_context.at_key_level else ''}"
            )

        # 4b) VWAP bucket classification - uses flow_candles (has VWAP bands)
        vwap_classification = self._classify_close_vs_vwap(flow_candles[-1])
        vwap_bucket_str = vwap_classification.get("bucket", "no_bands")
        flow_candles[-1].vwap_bucket = self._string_to_vwap_bucket(vwap_bucket_str)

        # 5) Regime-aware weights (candlestick capped + reduced in chop/exhaustion)
        weights = self._get_enhanced_weights(
            mmr=mmr_result.regime,
            exhaustion_score=exhaustion_score,
            include_patterns=include_patterns
        )

        long_score = sum(components[k]['long'] * weights.get(k, 0.0) for k in components)
        short_score = sum(components[k]['short'] * weights.get(k, 0.0) for k in components)

        session_adj = 1.0 #self._calculate_session_adjustment(flow_candles) - placeholder for future use
        volatility_adj = self._calculate_volatility_adjustment(flow_candles)
        adj_factor = session_adj * volatility_adj
        long_score *= adj_factor
        short_score *= adj_factor

        # 6) Safety clamp before downstream decisions
        long_score = _clamp01(long_score)
        short_score = _clamp01(short_score)

        # 7) Confidence — align with adjusted scores; guard finite
        base_conf = analysis_result.delta_confidence if _is_finite(analysis_result.delta_confidence) else 50.0
        confidence = self._calculate_base_confidence(base_conf, long_score, short_score, components)
        confidence = _clamp01(confidence)

        # 8) MMR overrides (post-aggregation)
        long_score, short_score, mmr_reason = self.apply_mmr_overrides(
            mmr=mmr_result.regime,
            long_score=long_score,
            short_score=short_score,
            exhaustion_score=exhaustion_score
        )
        notes.append(f"MMR Override reason {mmr_reason}")

        # Optional tiny punch if strong pattern aligns & not in chop/exhaustion
        if include_patterns and candlestick_context is not None:
            aligned = self._check_pattern_confluence(analysis_result, candlestick_context)
            if aligned and candlestick_context.with_volume and candlestick_context.confidence_score > 75 and intraday_mmr not in (
                    MMR.DEFENSIVE_CHOP_RISK, MMR.EXHAUSTION_REVERSE_PRONE):
                if candlestick_context.pattern_strength == CandlePattern.STRONG_BULLISH:
                    long_score = min(100.0, long_score * 1.05)
                elif candlestick_context.pattern_strength == CandlePattern.STRONG_BEARISH:
                    short_score = min(100.0, short_score * 1.05)

        long_score = float(max(0.0, min(100.0, long_score)))
        short_score = float(max(0.0, min(100.0, short_score)))

        # Pattern confluence
        pattern_confluence = False
        if include_patterns and candlestick_context is not None:
            pattern_confluence = self._check_pattern_confluence(analysis_result, candlestick_context)
        flow_candles[-1].pattern_confluence = pattern_confluence  # Capture pattern confluence on the candle

        # Confidence
        confidence = self._calculate_enhanced_confidence(
            confidence,
            candlestick_context if candlestick_context is not None else CandlestickContext(
                pattern_type=PatternType.NONE,
                pattern_strength=CandlePattern.NEUTRAL,
                pattern_name="none",
                at_key_level=False,
                with_volume=False,
                volume_ratio=1.0,
                pattern_description="",
                confidence_score=0.0
            ),
            pattern_confluence
        )

        if intraday_mmr == MMR.DEFENSIVE_CHOP_RISK:
            confidence = min(confidence, 65.0)
        if intraday_mmr == MMR.EXHAUSTION_REVERSE_PRONE and exhaustion_score >= 85:
            confidence = min(confidence, 60.0)

        net_score = long_score - short_score
        sig_strength, primary_direction = self._determine_signal_strength(
            long_score, short_score, confidence, components=components
        )

        # Strategy generation - uses pattern_candles for pattern context
        ctx_for_strategy = candlestick_context or self.pattern_analyzer.analyze_candlestick_context(pattern_candles)
        entry_strategy = self._generate_entry_strategy(primary_direction, pattern_candles, ctx_for_strategy)
        stop_strategy, stop = self._generate_stop_strategy(primary_direction, pattern_candles, ctx_for_strategy)
        target_strategy, target = self._generate_target_strategy(primary_direction, pattern_candles, ctx_for_strategy)

        position_size = self._determine_position_size(confidence, sig_strength.name.lower(), ctx_for_strategy)

        # Risk metrics - uses flow_candles (has ATR, etc.)
        risk_metrics = self._calculate_risk_metrics_for_trade(flow_candles, primary_direction)

        quality_score, entry_quality = self._assess_entry_quality(
            sig_strength, confidence, ctx_for_strategy, components
        )

        notes.append(
            "[OFA] WEIGHTS " + ", ".join([f"{k}={weights[k]:.2f}" for k in sorted(weights.keys()) if weights[k] > 0]))
        notes.append(f"[OFA] SCORES L={long_score:.1f} S={short_score:.1f} net={net_score:.1f} conf={confidence:.1f}")

        return OFSScore(
            entry_quality_score=quality_score,
            long_score=long_score,
            short_score=short_score,
            net_score=net_score,
            confidence=confidence,
            components=components,
            signal_strength=sig_strength,
            entry_quality=entry_quality,
            risk_reward=risk_metrics['risk_reward'],
            primary_direction=primary_direction,
            position_size=position_size,
            entry_strategy=entry_strategy,
            stop_strategy=stop_strategy,
            stop=stop,
            target=target,
            target_strategy=target_strategy,
            candlestick_context=candlestick_context,
            pattern_confluence=pattern_confluence,
            notes=notes
        )

    # ---------------------------------------------------------------------
    # FLOW / EXHAUSTION / MMR (added for clean hierarchy)
    # ---------------------------------------------------------------------

    def _divergence_dict(self, analysis_result: BaseFlowAnalysisResult) -> Dict[str, Any]:
        t = getattr(analysis_result, "divergence_type", None) or "none"
        s = getattr(analysis_result, "divergence_strength", 0) or 0
        return {"type": str(t), "strength": float(s)}

    def _absorption_dict(self, analysis_result: BaseFlowAnalysisResult) -> Dict[str, Any]:
        t = getattr(analysis_result, "absorption_type", None) or "none"
        s = getattr(analysis_result, "absorption_strength", 0) or 0
        return {"type": str(t), "strength": float(s)}

    def _compute_flow_state(
            self,
            candles: List[Candle],
            delta_type: str = "composite",
            min_confidence: float = 50.0
    ) -> FlowState:
        """
        FLOW is pre-regime: direction + energy, independent of MMR.
        Uses momentum + delta + buying pressure + delta trend + RVOL energizer.
        """
        if not candles or len(candles) < 3:
            return FlowState("neutral", 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0)

        momentum_score = float(self.calculate_momentum_score(candles) or 0.0)

        delta_field = self._get_delta_field(delta_type)
        recent = candles[-3:]
        weighted_delta_recent = sum(
            float(getattr(c, delta_field, 0.0) or 0.0) * float(c.delta_confidence or 50.0) / 100.0
            for c in recent
        )
        avg_bp_recent = sum(float(c.buying_pressure or 0.5) for c in recent) / 3.0

        look = getattr(self.cfg, "delta_trend_lookback", 6)
        delta_trend = float(self._calculate_delta_trend(candles[-look:] if len(candles) >= look else candles) or 0.0)

        conf = float(candles[-1].delta_confidence or 50.0)

        bull_votes = 0
        bear_votes = 0
        if momentum_score > 0.15:
            bull_votes += 1
        if momentum_score < -0.15:
            bear_votes += 1
        if weighted_delta_recent > 0:
            bull_votes += 1
        if weighted_delta_recent < 0:
            bear_votes += 1
        if avg_bp_recent > getattr(self.cfg, "buying_pressure_bull", 0.58):
            bull_votes += 1
        if avg_bp_recent < getattr(self.cfg, "buying_pressure_bear", 0.42):
            bear_votes += 1
        if delta_trend > 0:
            bull_votes += 1
        if delta_trend < 0:
            bear_votes += 1

        if conf < min_confidence:
            direction = "neutral"
        else:
            if bull_votes >= bear_votes + 2:
                direction = "bull"
            elif bear_votes >= bull_votes + 2:
                direction = "bear"
            else:
                direction = "neutral"

        mom_mag = min(1.0, abs(momentum_score))
        delta_mag = min(1.0, abs(weighted_delta_recent) / max(float(candles[-1].volume or 1.0), 1.0))
        if direction == "bull":
            align = 1.0 if (momentum_score > 0 and weighted_delta_recent > 0) else 0.5
        elif direction == "bear":
            align = 1.0 if (momentum_score < 0 and weighted_delta_recent < 0) else 0.5
        else:
            align = 0.3

        energy = 100.0 * (0.45 * mom_mag + 0.25 * (conf / 100.0) + 0.20 * delta_mag + 0.10 * align)

        # RVOL energizer - high volume amplifies, low volume dampens
        rvol = candles[-1].rvol or 1.0
        if rvol >= 2.0:
            rvol_mult = 1.20  # +20% energy for very high volume
        elif rvol >= 1.5:
            rvol_mult = 1.10  # +10% energy for high volume
        elif rvol >= 1.0:
            rvol_mult = 1.0  # normal
        elif rvol >= 0.5:
            rvol_mult = 0.90  # -10% energy for low volume
        else:
            rvol_mult = 0.80  # -20% energy for very low volume

        energy = energy * rvol_mult
        energy = float(max(0.0, min(100.0, energy)))

        return FlowState(direction, energy, conf, momentum_score, delta_trend, weighted_delta_recent, avg_bp_recent,
                         rvol, rvol_mult)

    def _compute_exhaustion_score(
            self,
            candles: List[Candle],
            flow_dir: str,
            momentum_score: float,
            delta_trend: float,
            divergence: Dict[str, Any],
            absorption: Dict[str, Any],
            order_flow_imbalance: Optional[Dict[str, Any]],
    ) -> float:
        """
        Measures 'stretch' + 'deceleration' + 'reversal risk' signals.
        This is used ONLY for regime/MMR, not for pattern scoring.
        """
        if not candles:
            return 0.0

        last = candles[-1]
        rva = float(last.range_vs_atr if last.range_vs_atr is not None else 1.0)

        bucket = self._classify_close_vs_vwap(last).get("bucket", "no_bands")
        vwap_stretch = 25.0 if bucket in ("above_2s", "below_2s") else 12.0 if bucket in (
            "between_1s_2s_above", "between_1s_2s_below") else 0.0

        range_stretch = 25.0 if rva >= 2.0 else 15.0 if rva >= 1.6 else 8.0 if rva <= 0.55 else 0.0

        accel = float(self._calculate_momentum_acceleration(candles) or 0.0)
        decel = 0.0
        if flow_dir == "bull" and accel < -0.08:
            decel = 15.0
        if flow_dir == "bear" and accel > 0.08:
            decel = 15.0

        delta_decel = 0.0
        if flow_dir == "bull" and delta_trend < 0:
            delta_decel = 12.0
        if flow_dir == "bear" and delta_trend > 0:
            delta_decel = 12.0

        div_type = (divergence or {}).get("type", "none")
        div_str = float((divergence or {}).get("strength", 0) or 0)
        div_score = 0.0
        if flow_dir == "bull" and div_type == "bearish_divergence":
            div_score = 10.0 + 0.2 * div_str
        if flow_dir == "bear" and div_type == "bullish_divergence":
            div_score = 10.0 + 0.2 * div_str

        abs_type = (absorption or {}).get("type", "none")
        abs_str = float((absorption or {}).get("strength", 0) or 0)
        abs_score = 0.0
        if flow_dir == "bull" and abs_type == "selling_absorption":
            abs_score = 8.0 + 0.25 * abs_str
        if flow_dir == "bear" and abs_type == "buying_absorption":
            abs_score = 8.0 + 0.25 * abs_str

        imb_score = 0.0
        if order_flow_imbalance and order_flow_imbalance.get("type") == "extreme":
            imb_dir = order_flow_imbalance.get("direction", "neutral")
            if (flow_dir == "bull" and imb_dir == "buy") or (flow_dir == "bear" and imb_dir == "sell"):
                imb_score = 10.0

        base = vwap_stretch + range_stretch + decel + delta_decel + div_score + abs_score + imb_score
        if flow_dir == "neutral":
            base *= 0.6

        return float(max(0.0, min(100.0, base)))

    def classify_intraday_mmr(
            self,
            candles: List[Candle],
            flow_dir: str,
            flow_energy: float,
            exhaustion_score: float,
            prev_mmr: Optional[MMR] = None,
    ) -> MMR:
        n = len(candles)
        if n < 5:
            return MMR.ROTATION_OR_BALANCE

        recent = candles[-5:]

        bull_bars = sum(1 for c in recent if c.close > c.open)
        bear_bars = 5 - bull_bars
        direction_strength = abs(bull_bars - bear_bars) / 5  # 0..1

        ranges = [c.high - c.low for c in recent]
        avg_prev = (sum(ranges[:-1]) / 4) if sum(ranges[:-1]) > 0 else 0.0
        range_expanding = avg_prev > 0 and ranges[-1] > avg_prev * 1.2

        hh = recent[-1].high > max(c.high for c in recent[:-1])
        ll = recent[-1].low < min(c.low for c in recent[:-1])

        momentum_score = 0.0

        # Flow contribution (0..40, no negative surprise)
        if flow_dir in ("bull", "bear"):
            momentum_score += max(0.0, min(40.0, flow_energy - 40.0))

        momentum_score += direction_strength * 25.0

        if range_expanding:
            momentum_score += 15.0

        if (flow_dir == "bull" and hh) or (flow_dir == "bear" and ll):
            momentum_score += 20.0

        # Exhaustion penalty
        if exhaustion_score >= 60:
            momentum_score -= (exhaustion_score - 60) * 0.5

        # Optional clamp for stability
        momentum_score = max(0.0, min(100.0, momentum_score))

        # --- Hysteresis ---
        if prev_mmr in (MMR.MOMENTUM_UP, MMR.MOMENTUM_DOWN):
            exit_threshold = 35.0
            if momentum_score < exit_threshold or exhaustion_score >= 75:
                return MMR.EXHAUSTION_REVERSE_PRONE if exhaustion_score >= 75 else MMR.ROTATION_OR_BALANCE

            # Stay in same momentum direction if flow is neutral
            if flow_dir == "bull":
                return MMR.MOMENTUM_UP
            if flow_dir == "bear":
                return MMR.MOMENTUM_DOWN
            return prev_mmr

        else:
            entry_threshold = 55.0
            if flow_dir in ("bull", "bear") and momentum_score >= entry_threshold and exhaustion_score < 70:
                return MMR.MOMENTUM_UP if flow_dir == "bull" else MMR.MOMENTUM_DOWN

            if exhaustion_score >= 70:
                return MMR.EXHAUSTION_REVERSE_PRONE

            # Less eager chop classification
            if flow_energy < 35 and direction_strength < 0.2:
                return MMR.DEFENSIVE_CHOP_RISK

            return MMR.ROTATION_OR_BALANCE

    def apply_mmr_overrides(
            self,
            mmr: "MMR",
            long_score: float,
            short_score: float,
            exhaustion_score: float,
    ) -> Tuple[float, float, str]:
        """
        Post-aggregation dampeners/boosters by regime.
        """
        reason = "mmr: none"

        if mmr == MMR.DEFENSIVE_CHOP_RISK:
            long_score *= 0.55
            short_score *= 0.55
            return long_score, short_score, "mmr: defensive dampen both"

        if mmr == MMR.ROTATION_OR_BALANCE:
            long_score = min(long_score, 68.0)
            short_score = min(short_score, 68.0)
            return long_score, short_score, "mmr: rotation cap extremes"

        if mmr == MMR.EXHAUSTION_REVERSE_PRONE:
            if long_score > short_score:
                long_score *= 0.70
                short_score *= 0.92
            else:
                short_score *= 0.70
                long_score *= 0.92

            if exhaustion_score >= 85:
                if long_score > short_score:
                    long_score = min(long_score, 58.0)
                else:
                    short_score = min(short_score, 58.0)

            return long_score, short_score, "mmr: exhaustion penalize continuation"

        if mmr == MMR.MOMENTUM_UP:
            long_score *= 1.10
            short_score *= 0.85
            return long_score, short_score, "mmr: momentum_up boost long"

        if mmr == MMR.MOMENTUM_DOWN:
            short_score *= 1.10
            long_score *= 0.85
            return long_score, short_score, "mmr: momentum_down boost short"

        return long_score, short_score, reason

    def _mmr_weight_adjustments(self, mmr: "MMR", exhaustion_score: float) -> Dict[str, float]:
        """
        Multiplicative weight adjustments per component (pre-normalization).
        """
        adj = {
            "microstructure": 1.0,
            "absorption": 1.0,
            "divergence": 1.0,
            "momentum": 1.0,
            "delta_regime": 1.0,
            "volume_profile": 1.0,
            "market_structure": 1.0,
        }

        if mmr == MMR.DEFENSIVE_CHOP_RISK:
            adj["microstructure"] = 0.65
            adj["momentum"] = 0.70
            adj["market_structure"] = 1.15
            adj["volume_profile"] = 1.10

        elif mmr == MMR.ROTATION_OR_BALANCE:
            adj["microstructure"] = 0.80
            adj["market_structure"] = 1.10
            adj["volume_profile"] = 1.05

        elif mmr == MMR.EXHAUSTION_REVERSE_PRONE:
            adj["microstructure"] = 0.70
            adj["divergence"] = 1.15
            adj["absorption"] = 1.10
            if exhaustion_score >= 85:
                adj["microstructure"] = 0.60
                adj["divergence"] = 1.25

        elif mmr in (MMR.MOMENTUM_UP, MMR.MOMENTUM_DOWN):
            adj["microstructure"] = 0.90
            adj["momentum"] = 1.10

        return adj

    def _get_enhanced_weights(self, mmr: "MMR", exhaustion_score: float, include_patterns: bool = True) -> Dict[
        str, float]:
        """
        Base weights × regime adjustments, with a HARD cap on candlestick influence.
        """
        w = {
            'microstructure': 0.23,
            'absorption': 0.05,
            'divergence': 0.10,
            'momentum': 0.17,
            'delta_regime': 0.10,
            'volume_profile': 0.07,
            'market_structure': 0.05,
        }

        # Candlestick is confirmation only: cap hard
        base_pattern_w = float(getattr(self, 'pattern_weight', 0.15))
        base_pattern_w = max(0.0, min(0.12, base_pattern_w))  # <= 12% before regime scaling
        if not include_patterns:
            base_pattern_w = 0.0

        # Reduce patterns in chop/exhaustion
        if mmr == MMR.DEFENSIVE_CHOP_RISK:
            base_pattern_w *= 0.45
        elif mmr == MMR.EXHAUSTION_REVERSE_PRONE:
            base_pattern_w *= 0.50 if exhaustion_score < 85 else 0.35
        elif mmr == MMR.ROTATION_OR_BALANCE:
            base_pattern_w *= 0.70
        else:
            base_pattern_w *= 0.80

        if include_patterns and base_pattern_w > 0:
            w['candlestick'] = base_pattern_w

        # Apply MMR adjustments to OF components
        adj = self._mmr_weight_adjustments(mmr, exhaustion_score)
        for k in list(w.keys()):
            if k in adj:
                w[k] *= float(adj[k])

        s = sum(w.values()) or 1.0
        return {k: v / s for k, v in w.items()}

    def _calculate_enhanced_confidence(self, base_confidence: float,
                                       candlestick_context: CandlestickContext,
                                       pattern_confluence: bool) -> float:
        """Calculate enhanced confidence with pattern factors"""
        confidence = base_confidence

        if pattern_confluence:
            confidence += 10

        if candlestick_context.with_volume:
            confidence += 5

        if candlestick_context.at_key_level:
            confidence += 3

        if candlestick_context.confidence_score > 80:
            confidence += 5

        return min(100, confidence)

    def _determine_position_size(self, confidence: float,
                                 signal_strength: str,
                                 candlestick_context: CandlestickContext) -> str:
        """Determine position size with pattern consideration"""
        if signal_strength == "strong" and confidence >= 70:
            return "full" if candlestick_context.confidence_score > 80 else "half"
        elif signal_strength == "moderate" and confidence >= 50:
            return "half"
        else:
            return "quarter"

    def _assess_entry_quality(
            self,
            signal_strength: SignalStrength,
            confidence: float,
            candlestick_context: CandlestickContext,
            components: Dict[str, Dict[str, float]] = None
    ) -> Tuple[float, EntryQuality]:
        """
        Toned-down entry quality:
        - Primary: signal_strength + overall confidence (+ small component confluence bonus)
        - Candles: confirmation only (small bonus), regime-aware damping in chop/exhaustion
        - Candles can penalize conflicts, but should not dominate the grade.
        """

        score = 0.0

        # ---------------------------
        # 1) Signal Strength (0-40)
        # ---------------------------
        strength_scores = {
            "very_strong": 40,
            "strong": 32,
            "moderate": 22,
            "weak": 10,
            "no_signal": 0
        }
        score += strength_scores[signal_strength.name.lower()]

        # --------------------------------
        # 2) Overall Confidence (0-40)
        # --------------------------------
        # Make this the biggest driver after strength.
        if confidence >= 90:
            score += 40
        elif confidence >= 80:
            score += 34
        elif confidence >= 70:
            score += 28
        elif confidence >= 60:
            score += 22
        elif confidence >= 50:
            score += 16
        elif confidence >= 40:
            score += 10
        else:
            score += 5

        # ------------------------------------------
        # 3) Component Confluence Bonus (0-12)
        # ------------------------------------------
        confluence_bonus = 0.0
        primary_dir = None
        if components:
            long_sum = sum(c.get("long", 0.0) for c in components.values())
            short_sum = sum(c.get("short", 0.0) for c in components.values())
            if abs(long_sum - short_sum) > 1e-6:
                primary_dir = "long" if long_sum > short_sum else "short"

                strong_agreements = 0
                total = 0
                for comp, sc in components.items():
                    if comp == "candlestick":
                        continue  # don't let candles contribute to confluence
                    total += 1
                    diff = abs(sc.get("long", 0.0) - sc.get("short", 0.0))
                    comp_dir = "long" if sc.get("long", 0.0) > sc.get("short", 0.0) else "short"
                    if comp_dir == primary_dir and diff >= 25:
                        strong_agreements += 1

                ratio = strong_agreements / max(total, 1)
                if ratio >= 0.70:
                    confluence_bonus = 12
                elif ratio >= 0.55:
                    confluence_bonus = 8
                elif ratio >= 0.40:
                    confluence_bonus = 4

        score += confluence_bonus

        # -------------------------------------------------
        # 4) Candlestick Confirmation Bonus (0-8, small)
        # -------------------------------------------------
        candle_bonus = 0.0
        conflict_penalty = 0.0

        if candlestick_context:
            # Regime-aware damping (if you have it in the last candle)
            # If not present, defaults are safe.
            mmr = getattr(getattr(candlestick_context, "notes", None), "mmr", None)  # unlikely
            # Better: try pulling from last candle if present in pipeline
            # (won't crash if absent)
            # Example: last candle might have 'intraday_mmr' or 'mmr'
            # We'll read it defensively:
            # NOTE: this function doesn't receive candles, so we can't read last candle reliably.
            # We'll damp by default based on pattern type strength only.

            # Pattern strength -> tiny bonus
            ps = candlestick_context.pattern_strength
            if ps in (CandlePattern.STRONG_BULLISH, CandlePattern.STRONG_BEARISH):
                candle_bonus += 4
            elif ps in (CandlePattern.BULLISH, CandlePattern.BEARISH):
                candle_bonus += 2
            elif ps == CandlePattern.NEUTRAL:
                candle_bonus += 0.5

            # Confidence -> tiny bonus
            pc = float(candlestick_context.confidence_score or 0.0)
            if pc >= 85:
                candle_bonus += 2
            elif pc >= 70:
                candle_bonus += 1

            # Volume confirmation -> tiny bonus
            if bool(candlestick_context.with_volume):
                candle_bonus += 1

            # Key level -> tiny bonus
            if bool(candlestick_context.at_key_level):
                candle_bonus += 1

            # Alignment / conflict (only if we can infer primary dir)
            if primary_dir and ps in (
                    CandlePattern.STRONG_BULLISH, CandlePattern.BULLISH,
                    CandlePattern.STRONG_BEARISH, CandlePattern.BEARISH
            ):
                pattern_is_bull = ps in (CandlePattern.STRONG_BULLISH, CandlePattern.BULLISH)
                pattern_is_bear = ps in (CandlePattern.STRONG_BEARISH, CandlePattern.BEARISH)

                if (primary_dir == "long" and pattern_is_bear) or (primary_dir == "short" and pattern_is_bull):
                    # conflict: penalize a bit, but not too hard
                    conflict_penalty += 6 if ps in (CandlePattern.STRONG_BULLISH, CandlePattern.STRONG_BEARISH) else 3

            # Hard cap: candles should never add more than 8 points
            candle_bonus = min(8.0, max(0.0, candle_bonus))

        score += candle_bonus
        score -= conflict_penalty

        # ------------------------------------------
        # 5) Global sanity penalties (small)
        # ------------------------------------------
        # If the signal is weak/no_signal, prevent inflated scores.
        if signal_strength in ("weak", "no_signal"):
            score = min(score, 62.0)

        # If confidence is very low, cap further
        if confidence < 40:
            score = min(score, 55.0)

        score = float(max(0.0, min(100.0, score)))

        # ------------------------------------------
        # 6) Map to EntryQuality
        # ------------------------------------------
        # Slightly stricter EXCELLENT threshold to avoid "pattern-induced excellence"
        if score >= 86:
            quality = EntryQuality.EXCELLENT
        elif score >= 70:
            quality = EntryQuality.GOOD
        elif score >= 52:
            quality = EntryQuality.FAIR
        else:
            quality = EntryQuality.POOR

        return score, quality

    def is_tradeable(
            self,
            last_candle: "Candle",
            trade_score: OFSScore,
            config: TradeabilityConfig = None
    ) -> OFSDecision:
        """
        Determine if current conditions warrant a trade.

        Decision Hierarchy:
        1. HARD BLOCKS (MMR defensive, insufficient data)
        2. FLOW CHECK (direction + energy)
        3. EXHAUSTION CHECK (continuation vs fade)
        4. SCORE THRESHOLDS (net, confidence, entry quality)
        5. CONVICTION & SIZING

        Returns:
            TradeDecision with allow_trade bool, action, sizing, and full reasoning
        """
        if config is None:
            config = TradeabilityConfig()

        # Compute trade score if not provided
        # if trade_score is None:
        #     trade_score = self.calculate_trade_score(
        #         candles=candles,
        #         daily_mmr=daily_mmr,
        #         include_patterns=True
        #     )

        reasons_for = []
        reasons_against = []
        warnings = []

        # Extract key metrics
        # last_candle = candles[-1]
        flow = getattr(last_candle, 'flow_state', None)
        exhaustion = getattr(last_candle, 'exhaustion_score', 0.0) or 0.0
        effective_mmr = getattr(last_candle, 'effective_mmr', None)
        intraday_mmr = getattr(last_candle, 'intraday_mmr', None)

        # Use effective_mmr if available, else intraday
        mmr = effective_mmr or intraday_mmr
        effective_mmr_name = effective_mmr.name if effective_mmr else "UNKNOWN"
        intraday_mmr_name = intraday_mmr.name if intraday_mmr else "UNKNOWN"

        flow_dir = flow.direction if flow else "neutral"
        flow_energy = flow.energy if flow else 0.0

        net_score = trade_score.net_score
        confidence = trade_score.confidence
        signal_strength = trade_score.signal_strength

        long_score = trade_score.long_score
        short_score = trade_score.short_score

        # Capture scoring trail notes from trade_score
        scoring_notes = trade_score.notes if trade_score.notes else []

        # Determine raw direction from scores
        if abs(net_score) < 4:
            raw_direction = "none"
        elif net_score > 0:
            raw_direction = "long"
        else:
            raw_direction = "short"

        # =================================================================
        # HARD BLOCKS
        # =================================================================

        # Block 1: Defensive chop regime
        if mmr and mmr.name == "DEFENSIVE_CHOP_RISK" and not config.allow_defensive_trades:
            reasons_against.append(f"MMR is DEFENSIVE_CHOP_RISK - high chop risk")
            return OFSDecision(
                allow_trade=False,
                action=TradeAction.NO_TRADE,
                direction="none",
                conviction="none",
                position_size="none",
                net_score=net_score,
                confidence=confidence,
                signal_strength=signal_strength,
                effective_mmr=effective_mmr_name,
                intraday_mmr=intraday_mmr_name,
                flow_direction=flow_dir,
                flow_energy=flow_energy,
                exhaustion_score=exhaustion,
                reasons_for=reasons_for,
                reasons_against=reasons_against,
                warnings=warnings,
                notes=scoring_notes
            )

        # Block 2: Flow energy too low
        if flow_energy < config.min_flow_energy:
            reasons_against.append(f"Flow energy too low: {flow_energy:.1f} < {config.min_flow_energy}")
            return OFSDecision(
                allow_trade=False,
                action=TradeAction.NO_TRADE,
                direction="none",
                conviction="none",
                position_size="none",
                net_score=net_score,
                confidence=confidence,
                signal_strength=signal_strength,
                effective_mmr=effective_mmr_name,
                intraday_mmr=intraday_mmr_name,
                flow_direction=flow_dir,
                flow_energy=flow_energy,
                exhaustion_score=exhaustion,
                reasons_for=reasons_for,
                reasons_against=reasons_against,
                warnings=warnings,
                notes=scoring_notes
            )

        # =================================================================
        # EXHAUSTION CHECK - Determines continuation vs fade
        # =================================================================

        is_exhausted = exhaustion >= config.max_exhaustion_for_continuation
        is_fade_candidate = exhaustion >= config.fade_min_exhaustion and config.allow_fade_trades

        if is_exhausted:
            warnings.append(f"High exhaustion: {exhaustion:.1f} - reversal risk elevated")

            if not config.allow_exhaustion_continuation and not is_fade_candidate:
                reasons_against.append("Exhaustion too high for continuation, fades disabled")
                return OFSDecision(
                    allow_trade=False,
                    action=TradeAction.NO_TRADE,
                    direction="none",
                    conviction="none",
                    position_size="none",
                    net_score=net_score,
                    confidence=confidence,
                    signal_strength=signal_strength,
                    effective_mmr=effective_mmr_name,
                    intraday_mmr=intraday_mmr_name,
                    flow_direction=flow_dir,
                    flow_energy=flow_energy,
                    exhaustion_score=exhaustion,
                    reasons_for=reasons_for,
                    reasons_against=reasons_against,
                    warnings=warnings,
                    notes=scoring_notes
                )

        # =================================================================
        # SCORE THRESHOLD CHECKS
        # =================================================================

        passes_net = abs(net_score) >= config.min_net_score
        passes_confidence = confidence >= config.min_confidence
        # passes_entry_quality = signal_strength.value >= config.min_signal_strength.value

        if passes_net:
            reasons_for.append(f"Net score {net_score:.1f} >= {config.min_net_score}")
        else:
            reasons_against.append(f"Net score {abs(net_score):.1f} < {config.min_net_score} (weak bias)")

        if passes_confidence:
            reasons_for.append(f"Confidence {confidence:.1f} >= {config.min_confidence}")
        else:
            reasons_against.append(f"Confidence {confidence:.1f} < {config.min_confidence}")

        # if passes_entry_quality:
        #     reasons_for.append(f"Signal strength ({signal_strength.name})")
        # else:
        #     reasons_against.append(f"Signal strength {signal_strength.name} < {config.min_signal_strength.name} (POOR)")

        # All thresholds must pass
        if not (passes_net and passes_confidence):  # and passes_entry_quality):
            return OFSDecision(
                allow_trade=False,
                action=TradeAction.NO_TRADE,
                direction="none",
                conviction="none",
                position_size="none",
                net_score=net_score,
                confidence=confidence,
                signal_strength=signal_strength,
                effective_mmr=effective_mmr_name,
                intraday_mmr=intraday_mmr_name,
                flow_direction=flow_dir,
                flow_energy=flow_energy,
                exhaustion_score=exhaustion,
                reasons_for=reasons_for,
                reasons_against=reasons_against,
                warnings=warnings,
                notes=scoring_notes
            )

        # =================================================================
        # DETERMINE ACTION & DIRECTION
        # =================================================================

        # Check for fade setup
        if is_fade_candidate and is_exhausted:
            # Fade goes AGAINST the flow direction
            if flow_dir == "bull":
                action = TradeAction.FADE_SHORT
                direction = "short"
                reasons_for.append(f"Fade setup: exhaustion {exhaustion:.1f} on bull flow")
            elif flow_dir == "bear":
                action = TradeAction.FADE_LONG
                direction = "long"
                reasons_for.append(f"Fade setup: exhaustion {exhaustion:.1f} on bear flow")
            else:
                # Neutral flow + exhaustion = no clear fade
                return OFSDecision(
                    allow_trade=False,
                    action=TradeAction.NO_TRADE,
                    direction="none",
                    conviction="none",
                    position_size="none",
                    net_score=net_score,
                    confidence=confidence,
                    signal_strength=signal_strength,
                    effective_mmr=effective_mmr_name,
                    intraday_mmr=intraday_mmr_name,
                    flow_direction=flow_dir,
                    flow_energy=flow_energy,
                    exhaustion_score=exhaustion,
                    reasons_for=reasons_for,
                    reasons_against=["Neutral flow with exhaustion - no clear fade direction"],
                    warnings=warnings,
                    notes=scoring_notes
                )

            warnings.append("FADE TRADE - counter-trend, use tight stops")
        else:
            # Normal continuation trade
            direction = raw_direction
            if direction == "long":
                action = TradeAction.LONG
            elif direction == "short":
                action = TradeAction.SHORT
            else:
                return OFSDecision(
                    allow_trade=False,
                    action=TradeAction.NO_TRADE,
                    direction="none",
                    conviction="none",
                    position_size="none",
                    net_score=net_score,
                    confidence=confidence,
                    signal_strength=signal_strength,
                    effective_mmr=effective_mmr_name,
                    intraday_mmr=intraday_mmr_name,
                    flow_direction=flow_dir,
                    flow_energy=flow_energy,
                    exhaustion_score=exhaustion,
                    reasons_for=reasons_for,
                    reasons_against=["No directional bias"],
                    warnings=warnings,
                    notes=scoring_notes
                )

        # =================================================================
        # CONVICTION LEVEL
        # =================================================================

        high_conviction = (
                abs(net_score) >= config.high_conviction_net and
                confidence >= config.high_conviction_confidence
        )
        medium_conviction = (
                abs(net_score) >= config.medium_conviction_net and
                confidence >= config.medium_conviction_confidence
        )

        if high_conviction:
            conviction = "high"
            # Upgrade action
            if action == TradeAction.LONG:
                action = TradeAction.STRONG_LONG
            elif action == TradeAction.SHORT:
                action = TradeAction.STRONG_SHORT
            reasons_for.append("High conviction setup")
        elif medium_conviction:
            conviction = "medium"
            reasons_for.append("Medium conviction setup")
        else:
            conviction = "low"
            # Downgrade action
            if action == TradeAction.LONG:
                action = TradeAction.WEAK_LONG
            elif action == TradeAction.SHORT:
                action = TradeAction.WEAK_SHORT
            warnings.append("Low conviction - consider reduced size or skip")

        # =================================================================
        # POSITION SIZING
        # =================================================================

        if signal_strength.value >= config.full_size_signal_strength.value and conviction == "high":
            position_size = "full"
        elif signal_strength.value >= config.half_size_signal_strength.value and conviction in ("high", "medium"):
            position_size = "half"
        else:
            position_size = "quarter"

        # Reduce size for fades
        if action in (TradeAction.FADE_LONG, TradeAction.FADE_SHORT):
            if position_size == "full":
                position_size = "half"
            elif position_size == "half":
                position_size = "quarter"
            warnings.append("Fade trade - position size reduced")

        # =================================================================
        # REGIME-SPECIFIC WARNINGS
        # =================================================================

        if mmr and mmr.name == "ROTATION_OR_BALANCE":
            warnings.append("Rotation regime - expect mean reversion, take profits early")

        if mmr and mmr.name == "EXHAUSTION_REVERSE_PRONE":
            warnings.append("Exhaustion regime - tight stops, watch for reversal")

        # Pattern confluence bonus
        if trade_score.pattern_confluence:
            reasons_for.append("Candlestick pattern confirms direction")

        # Flow alignment check
        if direction == "long" and flow_dir == "bull":
            reasons_for.append("Trade aligned with bull flow")
        elif direction == "short" and flow_dir == "bear":
            reasons_for.append("Trade aligned with bear flow")
        elif direction != "none" and flow_dir != "neutral":
            if not (action in (TradeAction.FADE_LONG, TradeAction.FADE_SHORT)):
                warnings.append(f"Trade direction ({direction}) vs flow ({flow_dir}) mismatch")

        # =================================================================
        # FINAL DECISION
        # =================================================================

        return OFSDecision(
            allow_trade=True,
            action=action,
            direction=direction,
            conviction=conviction,
            position_size=position_size,
            net_score=net_score,
            confidence=confidence,
            signal_strength=signal_strength,
            effective_mmr=effective_mmr_name,
            intraday_mmr=intraday_mmr_name,
            flow_direction=flow_dir,
            flow_energy=flow_energy,
            exhaustion_score=exhaustion,
            reasons_for=reasons_for,
            reasons_against=reasons_against,
            warnings=warnings,
            notes=scoring_notes
        )