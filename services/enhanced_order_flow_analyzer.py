# """
# Enhanced Order Flow Analyzer with Supply/Demand Zone Integration
# Inherits from OrderFlowAnalyzer and extends with candlestick pattern analysis
# """
#
# from dataclasses import dataclass
# from datetime import datetime
# from typing import List, Dict, Optional, Tuple
# from enum import Enum
# from services.candle_models import ZigZagSignalType
# # Import the base OrderFlowAnalyzer and related classes
# # Note: In production, this would be imported from the actual module
# from services.order_flow_analyzer import (
#     OrderFlowAnalyzer,
#     OFConfig,
#     OrderFlowPattern,
#     OrderFlowSignal,
#     OrderFlowPsychology,
#     OrderFlowDirection,
#     OrderFlowStrength,
#     OrderFlowAnalysisResult,
#     SignalStrength,
#     EntryQuality,
#     TradeScore
# )
#
# # Import the CandlestickPatternAnalyzer
# from services.market_correlation_analyzer import (
#     PatternType,
#     CandlePattern
# )
#
#
# @dataclass
# class CandlestickContext:
#     """Candlestick pattern context for order flow"""
#     pattern_type: PatternType
#     pattern_strength: CandlePattern
#     pattern_name: str
#     at_key_level: bool
#     with_volume: bool
#     volume_ratio: float
#     pattern_description: str
#     confidence_score: float
#
#
# @dataclass
# class EnhancedTradeScore(TradeScore):
#     """Extended TradeScore with candlestick context"""
#     candlestick_context: CandlestickContext = None
#     pattern_confluence: bool = False
#
#     def to_dict(self) -> Dict:
#         base_dict = super().to_dict()
#         if self.candlestick_context:
#             base_dict.update({
#                 'candlestick_pattern': self.candlestick_context.pattern_name,
#                 'pattern_strength': self.candlestick_context.pattern_strength.name,
#                 'pattern_confluence': self.pattern_confluence,
#                 'pattern_confidence': round(self.candlestick_context.confidence_score, 1),
#                 'pattern_with_volume': bool(self.candlestick_context.with_volume),
#                 'pattern_at_key_level': bool(self.candlestick_context.at_key_level),
#             })
#
#         return base_dict
#
#
# @dataclass
# class EnhancedOrderFlowAnalysisResult(OrderFlowAnalysisResult):
#     """Extended analysis result with candlestick information"""
#     candlestick_pattern: str = "none"
#     candlestick_strength: str = "neutral"
#     pattern_confidence: float = 0.0
#     pattern_order_flow_alignment: bool = False
#
#     def to_dict(self) -> Dict[str, str]:
#         d = super().to_dict()
#         d['candlestick_pattern'] = self.candlestick_pattern
#         d['candlestick_strength'] = self.candlestick_strength
#         d['pattern_confidence'] = f"{self.pattern_confidence:.1f}"
#         d['pattern_order_flow_alignment'] = str(self.pattern_order_flow_alignment)
#         return d
#
#
# class SimplifiedCandlestickAnalyzer:
#     """Simplified candlestick pattern analyzer without zones"""
#
#     @staticmethod
#     def identify_single_pattern(candle, prev_candle=None) -> Tuple[PatternType, CandlePattern]:
#         """Identify single and two-bar candlestick patterns"""
#         if not candle:
#             return PatternType.NONE, CandlePattern.NEUTRAL
#
#         o, h, l, c, vwap = candle.open, candle.high, candle.low, candle.close, candle.vwap
#         body = abs(c - o)
#         range_size = h - l
#
#         if range_size == 0:
#             return PatternType.NONE, CandlePattern.NEUTRAL
#
#         body_ratio = body / range_size
#         upper_wick = h - max(o, c)
#         lower_wick = min(o, c) - l
#         # -------- Thresholds (tune per symbol/TF) --------------------------------
#         DOJI_BODY_MAX = 0.10
#         MARU_BODY_MIN = 0.85
#         MARU_WICK_MAX_FRAC = 0.08
#         HAMMER_WICK_MULT = 2.0
#         HAMMER_UPPER_MAX_FRAC = 0.30
#         STAR_WICK_MULT = 2.0
#         STAR_LOWER_MAX_FRAC = 0.30
#         PIN_WICK_MULT = 3.0
#         PIN_DOM_MULT = 2.0
#
#         # Two-bar specific
#         STRONG_BODY_MIN = 0.60  # "strong body" for momentum/engulfing
#         CONFIRM_BODY_MIN = 0.45  # confirm bar body min for engulfing cont
#         eps = 1e-8
#
#         # -------- Two-bar patterns FIRST (need prev_candle) ----------------------
#         if prev_candle is not None:
#             po, ph, pl, pc = prev_candle.open, prev_candle.high, prev_candle.low, prev_candle.close
#             prev_rng = max(ph - pl, eps)
#             prev_body = abs(pc - po)
#             prev_body_ratio = prev_body / prev_rng
#
#             is_bull_prev = pc > po
#             is_bear_prev = pc < po
#             is_bull_cur = c > o
#             is_bear_cur = c < o
#
#             # 1) BULLISH_TWO_BAR_MOMENTUM:
#             #    Two consecutive strong bull bodies; 2nd closes above 1st high.
#             if is_bull_prev and is_bull_cur \
#                     and prev_body_ratio >= STRONG_BODY_MIN and body_ratio >= STRONG_BODY_MIN \
#                     and c > ph - eps and c > vwap - eps and (c - vwap) >= 0.1 * body:
#                 return PatternType.BULLISH_TWO_BAR_MOMENTUM, CandlePattern.STRONG_BULLISH
#             # 2) BEARISH_TWO_BAR_MOMENTUM: two strong bears; 2nd closes below 1st low
#             if is_bear_prev and is_bear_cur \
#                     and prev_body_ratio >= STRONG_BODY_MIN and body_ratio >= STRONG_BODY_MIN \
#                     and c < pl + eps and c < vwap + eps:
#                 return PatternType.BEARISH_TWO_BAR_MOMENTUM, CandlePattern.STRONG_BEARISH
#             # 3) BULLISH_ENGULFING_CONT:
#             #   Prev red; current bull with strong body; current body engulfs prev body;
#             #   current closes above prev high (continuation context).
#             engulf_body = (o <= pc + eps) and (c >= po - eps)
#             if (is_bear_prev and is_bull_cur and body_ratio >= CONFIRM_BODY_MIN and engulf_body and c > ph - eps and c > vwap - eps and
#                     (c - vwap) >= 0.1 * body):
#                 return PatternType.BULLISH_ENGULFING_CONT, CandlePattern.STRONG_BULLISH
#             # 4) BEARISH_ENGULFING_CONT: prev green; current strong bear; body engulfs; close below prev low
#             bearish_engulf_body = (o >= pc - eps) and (c <= po + eps)
#             if is_bull_prev and is_bear_cur and body_ratio >= CONFIRM_BODY_MIN \
#                     and bearish_engulf_body and c < pl + eps and c < vwap + eps:
#                 return PatternType.BEARISH_ENGULFING_CONT, CandlePattern.STRONG_BEARISH
#
#         # Doji - very small body
#         if body_ratio < DOJI_BODY_MAX:
#             return PatternType.DOJI, CandlePattern.NEUTRAL
#
#         # Hammer - small body at top, long lower wick
#         if lower_wick > body * HAMMER_WICK_MULT and upper_wick < body * HAMMER_UPPER_MAX_FRAC and body_ratio < 0.4:
#             return PatternType.HAMMER, CandlePattern.BULLISH
#
#         # Shooting Star - small body at bottom, long upper wick
#         if upper_wick > body * STAR_WICK_MULT and lower_wick < body * STAR_LOWER_MAX_FRAC and body_ratio < 0.4:
#             return PatternType.SHOOTING_STAR, CandlePattern.BEARISH
#
#         # Pin Bars - extreme wicks
#         if upper_wick > body * PIN_WICK_MULT and upper_wick > lower_wick * PIN_DOM_MULT:
#             return PatternType.PIN_BAR_BEAR, CandlePattern.BEARISH
#         if lower_wick > body * PIN_WICK_MULT and lower_wick > upper_wick * PIN_DOM_MULT:
#             return PatternType.PIN_BAR_BULL, CandlePattern.BULLISH
#
#         # Marubozu - strong body, minimal wicks
#         if body_ratio > MARU_BODY_MIN:
#             if c > o:
#                 return PatternType.MARUBOZU_BULL, CandlePattern.STRONG_BULLISH
#             else:
#                 return PatternType.MARUBOZU_BEAR, CandlePattern.STRONG_BEARISH
#
#         # Engulfing patterns (needs previous candle)
#         if prev_candle is not None:
#             prev_o, prev_c = prev_candle.open, prev_candle.close
#
#             # Bullish Engulfing
#             if prev_c < prev_o and c > o:
#                 if o <= prev_c and c >= prev_o and body > abs(prev_c - prev_o):
#                     return PatternType.BULLISH_ENGULFING, CandlePattern.STRONG_BULLISH
#
#             # Bearish Engulfing
#             if prev_c > prev_o and c < o:
#                 if o >= prev_c and c <= prev_o and body > abs(prev_c - prev_o):
#                     return PatternType.BEARISH_ENGULFING, CandlePattern.STRONG_BEARISH
#
#             # Inside Bar
#             if h <= prev_candle.high and l >= prev_candle.low:
#                 return PatternType.INSIDE_BAR, CandlePattern.NEUTRAL
#
#         # Default based on direction
#         if c > o:
#             return PatternType.NONE, CandlePattern.BULLISH
#         elif c < o:
#             return PatternType.NONE, CandlePattern.BEARISH
#         else:
#             return PatternType.NONE, CandlePattern.NEUTRAL
#
#     @staticmethod
#     def identify_multi_pattern(candles: List) -> Tuple[PatternType, CandlePattern]:
#         """Identify three-bar patterns"""
#         if len(candles) < 3:
#             return PatternType.NONE, CandlePattern.NEUTRAL
#
#         # Get last 3 candles
#         c1, c2, c3 = candles[-3], candles[-2], candles[-1]
#
#         # Three White Soldiers
#         if (c1.close > c1.open and c2.close > c2.open and c3.close > c3.open and
#                 c2.close > c1.close and c3.close > c2.close and
#                 c2.open > c1.open and c3.open > c2.open):
#             return PatternType.THREE_WHITE_SOLDIERS, CandlePattern.STRONG_BULLISH
#
#         # Three Black Crows
#         if (c1.close < c1.open and c2.close < c2.open and c3.close < c3.open and
#                 c2.close < c1.close and c3.close < c2.close and
#                 c2.open < c1.open and c3.open < c2.open):
#             return PatternType.THREE_BLACK_CROWS, CandlePattern.STRONG_BEARISH
#
#         # Morning Star (bullish reversal)
#         if (c1.close < c1.open and
#                 abs(c2.close - c2.open) < (c2.high - c2.low) * 0.3 and
#                 c3.close > c3.open and
#                 c3.close > (c1.open + c1.close) / 2):
#             return PatternType.MORNING_STAR, CandlePattern.STRONG_BULLISH
#
#         # Evening Star (bearish reversal)
#         if (c1.close > c1.open and
#                 abs(c2.close - c2.open) < (c2.high - c2.low) * 0.3 and
#                 c3.close < c3.open and
#                 c3.close < (c1.open + c1.close) / 2):
#             return PatternType.EVENING_STAR, CandlePattern.STRONG_BEARISH
#
#         if c3.close > c3.open and c3.zSignal is not None and c3.zSignal.signal_type == ZigZagSignalType.BOTTOM and c3.is_z_bull_bar:
#             return PatternType.Z_BOTTOM, CandlePattern.STRONG_BULLISH
#
#         if c3.close < c3.open and c3.zSignal is not None and c3.zSignal.signal_type == ZigZagSignalType.TOP and c3.is_z_bear_bar:
#             return PatternType.Z_TOP, CandlePattern.STRONG_BEARISH
#         return PatternType.NONE, CandlePattern.NEUTRAL
#
# class EnhancedOrderFlowAnalyzer(OrderFlowAnalyzer):
#     """
#     Enhanced Order Flow Analyzer that inherits from OrderFlowAnalyzer
#     and adds candlestick pattern analysis (without supply/demand zones)
#     """
#
#     def __init__(self, cfg: OFConfig = None):
#         """Initialize with base config plus candlestick analyzer"""
#         if cfg is None:
#             cfg = OFConfig()
#         super().__init__(cfg)
#
#         # Add simplified candlestick pattern analyzer
#         self.candlestick_analyzer = SimplifiedCandlestickAnalyzer()
#
#         # Configuration for candlestick features
#         self.pattern_weight = getattr(cfg, 'pattern_weight', 0.15)
#         self.volume_confirmation_mult = getattr(cfg, 'volume_confirmation_mult', 1.2)
#         self.key_level_lookback = getattr(cfg, 'key_level_lookback', 20)
#
#     def analyze_candlestick_context(self, candles: List["Candle"]) -> CandlestickContext:
#         """Analyze candlestick patterns and context"""
#         if len(candles) < 2:
#             return CandlestickContext(
#                 pattern_type=PatternType.NONE,
#                 pattern_strength=CandlePattern.NEUTRAL,
#                 pattern_name="none",
#                 at_key_level=False,
#                 with_volume=False,
#                 volume_ratio=1.0,
#                 pattern_description="Insufficient data",
#                 confidence_score=0.0
#             )
#
#         current = candles[-1]
#         prev = candles[-2] if len(candles) > 1 else None
#
#         # Identify single-bar pattern
#         pattern_type, pattern_strength = self.candlestick_analyzer.identify_single_pattern(
#             current, prev
#         )
#
#         # Check for multi-bar patterns (override single if stronger)
#         if len(candles) >= 3:
#             multi_pattern, multi_strength = self.candlestick_analyzer.identify_multi_pattern(
#                 candles[-5:] if len(candles) >= 5 else candles
#             )
#             if multi_pattern != PatternType.NONE:
#                 # Multi-patterns are generally stronger signals
#                 pattern_type = multi_pattern
#                 pattern_strength = multi_strength
#
#         # Check if at key level (support/resistance)
#         at_key_level = self._check_key_level(current, candles)
#
#         # Check volume confirmation
#         volume_ratio = self._calculate_volume_ratio(current, candles)
#         # with_volume = volume_ratio > self.volume_confirmation_mult
#         vz = getattr(current, 'vol_z_session', getattr(current, 'vol_z', 0.0)) or 0.0
#         with_volume = (abs(vz) >= 1.0)  # ~ > 1 std dev above session mean
#
#         # Calculate pattern confidence
#         confidence_score = self._calculate_pattern_confidence(
#             pattern_type, pattern_strength, with_volume, at_key_level
#         )
#
#         # Generate description
#         description = self._generate_pattern_description(
#             pattern_type, pattern_strength, with_volume, at_key_level
#         )
#
#         return CandlestickContext(
#             pattern_type=pattern_type,
#             pattern_strength=pattern_strength,
#             pattern_name=pattern_type.value,
#             at_key_level=at_key_level,
#             with_volume=with_volume,
#             volume_ratio=volume_ratio,
#             pattern_description=description,
#             confidence_score=confidence_score
#         )
#
#     def analyze_order_flow_pattern(self,
#                                    candles: List["Candle"],
#                                    is_simulated: bool = False,
#                                    ensure_enriched: str = "session",
#                                    delta_type: str = "composite",
#                                    min_confidence: float = 50.0,
#                                    include_patterns: bool = True) -> EnhancedOrderFlowAnalysisResult:
#         """Override base method to include candlestick analysis"""
#         # Get base analysis from parent class
#         base_result = super().analyze_order_flow_pattern(
#             candles, is_simulated, ensure_enriched, delta_type, min_confidence
#         )
#
#         if not include_patterns:
#             return self._wrap_base_result(base_result)
#
#         # Analyze candlestick patterns
#         candlestick_context = self.analyze_candlestick_context(candles)
#
#         # Check pattern-order flow alignment
#         pattern_alignment = self._check_pattern_orderflow_alignment(
#             base_result, candlestick_context
#         )
#
#         # Adjust strength based on pattern confluence
#         enhanced_strength = self._enhance_strength_with_pattern(
#             base_result.strength, candlestick_context, pattern_alignment
#         )
#
#         # Create enhanced result
#         return EnhancedOrderFlowAnalysisResult(
#             pattern=base_result.pattern,
#             psychology=base_result.psychology,
#             signal=base_result.signal,
#             direction=base_result.direction,
#             strength=enhanced_strength,
#             micro_confidence=base_result.micro_confidence,
#             absorption_type=base_result.absorption_type,
#             absorption_strength=base_result.absorption_strength,
#             divergence_type=base_result.divergence_type,
#             divergence_strength=base_result.divergence_strength,
#             delta_confidence=base_result.delta_confidence,
#             momentum_score=base_result.momentum_score,
#             volume_profile=base_result.volume_profile,
#             order_flow_imbalance=base_result.order_flow_imbalance,
#             candlestick_pattern=candlestick_context.pattern_name,
#             candlestick_strength=candlestick_context.pattern_strength.name,
#             pattern_confidence=candlestick_context.confidence_score,
#             pattern_order_flow_alignment=pattern_alignment
#         )
#
#     def calculate_trade_score(self,
#                               candles: List["Candle"],
#                               analysis_result: Optional[OrderFlowAnalysisResult] = None,
#                               include_patterns: bool = True) -> EnhancedTradeScore:
#         """Override base method to include candlestick scoring"""
#         if analysis_result is None:
#             analysis_result = self.analyze_order_flow_pattern(
#                 candles, ensure_enriched="session", include_patterns=include_patterns
#             )
#
#         # Get base trade score from parent class
#         base_score = super().calculate_trade_score(candles, analysis_result)
#
#         if not include_patterns:
#             return self._wrap_base_score(base_score)
#
#         # Get candlestick context
#         candlestick_context = self.analyze_candlestick_context(candles)
#
#         # Add candlestick component to scoring
#         enhanced_components = dict(base_score.components)
#         enhanced_components['candlestick'] = self._score_candlestick_pattern(candlestick_context)
#
#         # w = max(0.0, min(0.3, self.pattern_weight))  # cap to 30%
#         # c = enhanced_components['candlestick']
#         # c_long = max(0.0, min(100.0, c['long']))
#         # c_short = max(0.0, min(100.0, c['short']))
#         # long_score = base_score.long_score + w * (c_long - base_score.long_score)
#         # short_score = base_score.short_score + w * (c_short - base_score.short_score)
#         weights = self._get_enhanced_weights()
#         long_score = sum(enhanced_components[key]['long'] * weights.get(key, 0.05)
#                          for key in enhanced_components)
#         short_score = sum(enhanced_components[key]['short'] * weights.get(key, 0.05)
#                           for key in enhanced_components)
#         # Optional punch if strong + vol confirmed
#         if candlestick_context.with_volume and candlestick_context.confidence_score > 70:
#             if candlestick_context.pattern_strength == CandlePattern.STRONG_BULLISH:
#                 long_score = min(100.0, long_score * 1.15)
#             elif candlestick_context.pattern_strength == CandlePattern.BULLISH:
#                 long_score = min(100.0, long_score * 1.1)
#             elif candlestick_context.pattern_strength == CandlePattern.STRONG_BEARISH:
#                 short_score = min(100.0, short_score * 1.15)
#             elif candlestick_context.pattern_strength == CandlePattern.BEARISH:
#                 short_score = min(100.0, short_score * 1.1)
#         # Also keep them non-negative
#         long_score = max(0.0, min(100.0, long_score))
#         short_score = max(0.0, min(100.0, short_score))
#         # Recalculate weighted scores
#         # weights = self._get_enhanced_weights()
#         # long_score = sum(enhanced_components[key]['long'] * weights.get(key, 0.05)
#         #                  for key in enhanced_components)
#         # short_score = sum(enhanced_components[key]['short'] * weights.get(key, 0.05)
#         #                   for key in enhanced_components)
#         #
#         # # Apply pattern-based adjustments
#         # if candlestick_context.with_volume and candlestick_context.confidence_score > 70:
#         #     if candlestick_context.pattern_strength in [CandlePattern.STRONG_BULLISH, CandlePattern.BULLISH]:
#         #         long_score *= 1.1
#         #     elif candlestick_context.pattern_strength in [CandlePattern.STRONG_BEARISH, CandlePattern.BEARISH]:
#         #         short_score *= 1.1
#
#         # Check pattern confluence
#         pattern_confluence = self._check_pattern_confluence(analysis_result, candlestick_context)
#
#         # Calculate confidence
#         confidence = self._calculate_enhanced_confidence(
#             base_score.confidence, candlestick_context, pattern_confluence
#         )
#
#         # Determine signal metrics
#         net_score = long_score - short_score
#         signal_strength, primary_direction = self._determine_signal_strength(
#             long_score, short_score, confidence
#         )
#
#         # Generate strategies with pattern awareness
#         entry_strategy = self._generate_enhanced_entry_strategy(
#             primary_direction, candles, candlestick_context
#         )
#         stop_strategy = self._generate_enhanced_stop_strategy(
#             primary_direction, candles, candlestick_context
#         )
#         target_strategy = self._generate_enhanced_target_strategy(
#             primary_direction, candles, candlestick_context
#         )
#
#         # Determine position sizing
#         position_size = self._determine_enhanced_position_size(
#             confidence, signal_strength, candlestick_context
#         )
#
#         # Calculate risk metrics
#         risk_metrics = self._calculate_risk_metrics_for_trade(candles, primary_direction)
#
#         # Assess entry quality
#         quality_score, entry_quality = self._assess_enhanced_entry_quality(
#             signal_strength, confidence, candlestick_context, enhanced_components
#         )
#
#         sig_strength = self._convert_signal_strength(signal_strength)
#
#         return EnhancedTradeScore(
#             entry_quality_score=quality_score,
#             long_score=long_score,
#             short_score=short_score,
#             net_score=net_score,
#             confidence=confidence,
#             components=enhanced_components,
#             signal_strength=sig_strength,
#             entry_quality=entry_quality,
#             risk_reward=risk_metrics['risk_reward'],
#             primary_direction=primary_direction,
#             position_size=position_size,
#             entry_strategy=entry_strategy,
#             stop_strategy=stop_strategy,
#             target_strategy=target_strategy,
#             candlestick_context=candlestick_context,
#             pattern_confluence=pattern_confluence
#         )
#
#     # Helper methods
#
#     def _check_key_level(self, last, candles) -> bool:
#         # Reuse existing helpers for coherence with scoring
#         return self._is_at_support(candles) or self._is_at_resistance(candles)
#
#     def _calculate_volume_ratio(self, current, candles) -> float:
#         # Prefer session z-score when available
#         vz = getattr(current, 'vol_z_session', getattr(current, 'vol_z', 0.0)) or 0.0
#         # Convert a z-score back to a rough multiplicative ratio (approx): 1 + 0.5*|z|
#         return 1.0 + 0.5 * abs(vz)
#
#     def _calculate_pattern_confidence(self, pattern_type: PatternType,
#                                       pattern_strength: CandlePattern,
#                                       with_volume: bool,
#                                       at_key_level: bool) -> float:
#         """Calculate confidence score for the pattern"""
#         confidence = 50.0  # Base confidence
#
#         # Pattern strength contribution
#         if pattern_strength == CandlePattern.STRONG_BULLISH or pattern_strength == CandlePattern.STRONG_BEARISH:
#             confidence += 20
#         elif pattern_strength == CandlePattern.BULLISH or pattern_strength == CandlePattern.BEARISH:
#             confidence += 10
#
#         # Specific pattern bonuses
#         strong_patterns = [
#             PatternType.BULLISH_ENGULFING, PatternType.BEARISH_ENGULFING,
#             PatternType.MORNING_STAR, PatternType.EVENING_STAR,
#             PatternType.THREE_WHITE_SOLDIERS, PatternType.THREE_BLACK_CROWS
#         ]
#         if pattern_type in strong_patterns:
#             confidence += 15
#
#         # Context bonuses
#         if with_volume:
#             confidence += 10
#         if at_key_level:
#             confidence += 5
#
#         return min(100, confidence)
#
#     def _generate_pattern_description(self, pattern_type: PatternType,
#                                       pattern_strength: CandlePattern,
#                                       with_volume: bool,
#                                       at_key_level: bool) -> str:
#         """Generate descriptive text for the pattern"""
#         desc = f"{pattern_type.value} ({pattern_strength.name})"
#
#         modifiers = []
#         if with_volume:
#             modifiers.append("Volume Confirmed")
#         if at_key_level:
#             modifiers.append("At Key Level")
#
#         if modifiers:
#             desc += " - " + ", ".join(modifiers)
#
#         return desc
#
#     def _check_pattern_orderflow_alignment(self, base_result, ctx) -> bool:
#         bullish = ctx.pattern_strength in (CandlePattern.BULLISH, CandlePattern.STRONG_BULLISH)
#         bearish = ctx.pattern_strength in (CandlePattern.BEARISH, CandlePattern.STRONG_BEARISH)
#
#         ms = getattr(base_result, 'momentum_score', 0.0)
#         if abs(ms) > 0.05:  # ignore micro noise
#             return (bullish and ms > 0) or (bearish and ms < 0)
#
#         dirn = (getattr(base_result, 'direction', '') or '').lower()
#         return (bullish and dirn == 'bullish') or (bearish and dirn == 'bearish')
#
#     def _enhance_strength_with_pattern(self, base_strength: str,
#                                        candlestick_context: CandlestickContext,
#                                        pattern_alignment: bool) -> str:
#         """Enhance signal strength based on pattern confluence"""
#         if pattern_alignment and candlestick_context.confidence_score > 70:
#             if base_strength == "Weak":
#                 return "Moderate"
#             elif base_strength == "Moderate":
#                 return "Strong"
#
#         return base_strength
#
#     def _wrap_base_result(self, base_result: OrderFlowAnalysisResult) -> EnhancedOrderFlowAnalysisResult:
#         """Wrap base result in enhanced result"""
#         return EnhancedOrderFlowAnalysisResult(
#             pattern=base_result.pattern,
#             psychology=base_result.psychology,
#             signal=base_result.signal,
#             direction=base_result.direction,
#             strength=base_result.strength,
#             micro_confidence=base_result.micro_confidence,
#             absorption_type=base_result.absorption_type,
#             absorption_strength=base_result.absorption_strength,
#             divergence_type=base_result.divergence_type,
#             divergence_strength=base_result.divergence_strength,
#             delta_confidence=base_result.delta_confidence,
#             momentum_score=base_result.momentum_score,
#             volume_profile=base_result.volume_profile,
#             order_flow_imbalance=base_result.order_flow_imbalance
#         )
#
#     def _wrap_base_score(self, base_score: TradeScore) -> EnhancedTradeScore:
#         """Wrap base trade score in enhanced score"""
#         return EnhancedTradeScore(
#             entry_quality_score=base_score.entry_quality_score,
#             long_score=base_score.long_score,
#             short_score=base_score.short_score,
#             net_score=base_score.net_score,
#             confidence=base_score.confidence,
#             components=base_score.components,
#             signal_strength=base_score.signal_strength,
#             entry_quality=base_score.entry_quality,
#             risk_reward=base_score.risk_reward,
#             primary_direction=base_score.primary_direction,
#             position_size=base_score.position_size,
#             entry_strategy=base_score.entry_strategy,
#             stop_strategy=base_score.stop_strategy,
#             target_strategy=base_score.target_strategy
#         )
#
#     def _get_enhanced_weights(self) -> Dict[str, float]:
#         w = {
#             'microstructure': 0.22,
#             'absorption': 0.09,
#             'divergence': 0.09,
#             'momentum': 0.18,
#             'delta_regime': 0.10,
#             'volume_profile': 0.10,
#             'market_structure': 0.05,
#             'candlestick': float(getattr(self, 'pattern_weight', 0.17)),
#         }
#         s = sum(w.values()) or 1.0
#         return {k: v / s for k, v in w.items()}
#
#     def _score_candlestick_pattern(self, ctx: CandlestickContext) -> Dict[str, float]:
#         # Baselines per pattern strength
#         if ctx.pattern_strength == CandlePattern.STRONG_BULLISH:
#             base = (85, 15)
#         elif ctx.pattern_strength == CandlePattern.BULLISH:
#             base = (65, 25)
#         elif ctx.pattern_strength == CandlePattern.STRONG_BEARISH:
#             base = (15, 85)
#         elif ctx.pattern_strength == CandlePattern.BEARISH:
#             base = (25, 65)
#         elif ctx.pattern_strength == CandlePattern.NEUTRAL:
#             base = (40, 40)
#         else:
#             base = (30, 30)
#
#         conf = max(0.0, min(1.0, ctx.confidence_score / 100.0))
#         # Pull toward neutral (40/40) when confidence is low; keep directional bias when high.
#         long = 40 + conf * (base[0] - 40)
#         short = 40 + conf * (base[1] - 40)
#         return {'long': long, 'short': short}
#
#     def _check_pattern_confluence(self, analysis_result,
#                                   ctx: CandlestickContext) -> bool:
#         dirn = getattr(analysis_result, 'direction', '').lower()
#         bullish = ctx.pattern_strength in (CandlePattern.BULLISH, CandlePattern.STRONG_BULLISH)
#         bearish = ctx.pattern_strength in (CandlePattern.BEARISH, CandlePattern.STRONG_BEARISH)
#         if bullish and dirn == 'bullish': return True
#         if bearish and dirn == 'bearish': return True
#         return False
#
#     def _calculate_enhanced_confidence(self, base_confidence: float,
#                                        candlestick_context: CandlestickContext,
#                                        pattern_confluence: bool) -> float:
#         """Calculate enhanced confidence with pattern factors"""
#         confidence = base_confidence
#
#         if pattern_confluence:
#             confidence += 10
#
#         if candlestick_context.with_volume:
#             confidence += 5
#
#         if candlestick_context.at_key_level:
#             confidence += 3
#
#         if candlestick_context.confidence_score > 80:
#             confidence += 5
#
#         return min(100, confidence)
#
#     def _generate_enhanced_entry_strategy(self, direction: str,
#                                           candles: List["Candle"],
#                                           candlestick_context: CandlestickContext) -> str:
#         if direction == "neutral":
#             return "No entry – wait for clearer signal or confirmation"
#         """Generate entry strategy with pattern awareness"""
#         last = candles[-1]
#
#         # Pattern-specific entry strategies
#         if candlestick_context.pattern_type == PatternType.HAMMER and direction == "long":
#             return f"Enter long above hammer high at {last.high:.2f}"
#         elif candlestick_context.pattern_type == PatternType.SHOOTING_STAR and direction == "short":
#             return f"Enter short below shooting star low at {last.low:.2f}"
#         elif candlestick_context.pattern_type in [PatternType.BULLISH_ENGULFING, PatternType.MORNING_STAR]:
#             return f"Enter long at {last.close:.2f} - Bullish reversal pattern"
#         elif candlestick_context.pattern_type in [PatternType.BEARISH_ENGULFING, PatternType.EVENING_STAR]:
#             return f"Enter short at {last.close:.2f} - Bearish reversal pattern"
#
#         # Default entry
#         return f"Enter {direction} at {last.close:.2f}"
#
#     def _generate_enhanced_stop_strategy(self, direction: str,
#                                          candles: List["Candle"],
#                                          candlestick_context: CandlestickContext) -> str:
#         if direction == "neutral":
#             return "N/A"
#         """Generate stop strategy with pattern awareness"""
#         last = candles[-1]
#         atr = self._calculate_simple_atr(candles)
#
#         # Pattern-specific stops
#         if candlestick_context.pattern_type == PatternType.HAMMER and direction == "long":
#             return f"Stop below hammer low at {last.low - 0.1 * atr:.2f}"
#         elif candlestick_context.pattern_type == PatternType.SHOOTING_STAR and direction == "short":
#             return f"Stop above shooting star high at {last.high + 0.1 * atr:.2f}"
#
#         # Default ATR-based stop
#         if direction == "long":
#             return f"Stop at {last.close - 1.5 * atr:.2f} (1.5 ATR)"
#         else:
#             return f"Stop at {last.close + 1.5 * atr:.2f} (1.5 ATR)"
#
#     def _generate_enhanced_target_strategy(self, direction: str,
#                                            candles: List["Candle"],
#                                            candlestick_context: CandlestickContext) -> str:
#         if direction == "neutral":
#             return "N/A"
#         """Generate target strategy with pattern awareness"""
#         last = candles[-1]
#         atr = self._calculate_simple_atr(candles)
#
#         # Adjust targets based on pattern strength
#         if candlestick_context.pattern_strength in [CandlePattern.STRONG_BULLISH, CandlePattern.STRONG_BEARISH]:
#             mult1, mult2 = 2.5, 4.0
#         else:
#             mult1, mult2 = 2.0, 3.0
#
#         if direction == "long":
#             target1 = last.close + atr * mult1
#             target2 = last.close + atr * mult2
#             return f"T1: {target1:.2f} ({mult1:.1f}x ATR), T2: {target2:.2f} ({mult2:.1f}x ATR)"
#         else:
#             target1 = last.close - atr * mult1
#             target2 = last.close - atr * mult2
#             return f"T1: {target1:.2f} ({mult1:.1f}x ATR), T2: {target2:.2f} ({mult2:.1f}x ATR)"
#
#     def _determine_enhanced_position_size(self, confidence: float,
#                                           signal_strength: str,
#                                           candlestick_context: CandlestickContext) -> str:
#         """Determine position size with pattern consideration"""
#         if signal_strength == "strong" and confidence >= 70:
#             return "full" if candlestick_context.confidence_score > 80 else "half"
#         elif signal_strength == "moderate" and confidence >= 50:
#             return "half"
#         else:
#             return "quarter"
#
#     def _assess_enhanced_entry_quality(self, signal_strength: str,
#                                        confidence: float,
#                                        candlestick_context: CandlestickContext,
#                                        components: Dict[str, Dict[str, float]] = None) -> Tuple[float, EntryQuality]:
#
#         """
#         Assess entry quality based on signal characteristics and pattern confluence.
#
#         Scoring factors:
#         - Signal strength (very_strong, strong, moderate, weak)
#         - Overall confidence level
#         - Candlestick pattern type and strength
#         - Volume confirmation
#         - Component confluence and agreement
#
#         Returns: (score, EntryQuality)
#         """
#         score = 0.0
#
#         # 1. Signal Strength Scoring (0-35 points)
#         strength_scores = {
#             "very_strong": 35,
#             "strong": 28,
#             "moderate": 20,
#             "weak": 10,
#             "no_signal": 0
#         }
#         score += strength_scores.get(signal_strength, 5)
#
#         # 2. Confidence Level Scoring (0-30 points)
#         if confidence >= 85:
#             score += 30
#         elif confidence >= 75:
#             score += 25
#         elif confidence >= 65:
#             score += 20
#         elif confidence >= 55:
#             score += 15
#         elif confidence >= 45:
#             score += 10
#         elif confidence >= 35:
#             score += 5
#         else:
#             score += 2
#
#         # 3. Candlestick Pattern Analysis (0-35 points)
#         if candlestick_context:
#
#             # 3a. Pattern Type Score (0-15 points)
#             # Premium reversal patterns
#             premium_patterns = {
#                 PatternType.MORNING_STAR: 15,
#                 PatternType.EVENING_STAR: 15,
#                 PatternType.BULLISH_ENGULFING: 13,
#                 PatternType.BEARISH_ENGULFING: 13,
#                 PatternType.THREE_WHITE_SOLDIERS: 14,
#                 PatternType.THREE_BLACK_CROWS: 14,
#             }
#
#             # Strong single-candle patterns
#             strong_patterns = {
#                 PatternType.HAMMER: 10,
#                 PatternType.SHOOTING_STAR: 10,
#                 PatternType.MARUBOZU_BULL: 11,
#                 PatternType.MARUBOZU_BEAR: 11,
#                 PatternType.PIN_BAR_BULL: 10,
#                 PatternType.PIN_BAR_BEAR: 10,
#             }
#
#             # Neutral/continuation patterns
#             neutral_patterns = {
#                 PatternType.INSIDE_BAR: 7,
#                 PatternType.DOJI: 5,
#             }
#
#             if candlestick_context.pattern_type in premium_patterns:
#                 score += premium_patterns[candlestick_context.pattern_type]
#             elif candlestick_context.pattern_type in strong_patterns:
#                 score += strong_patterns[candlestick_context.pattern_type]
#             elif candlestick_context.pattern_type in neutral_patterns:
#                 score += neutral_patterns[candlestick_context.pattern_type]
#             elif candlestick_context.pattern_type != PatternType.NONE:
#                 score += 3
#
#             # 3b. Pattern Strength Score (0-10 points)
#             pattern_strength_scores = {
#                 CandlePattern.STRONG_BULLISH: 10,
#                 CandlePattern.STRONG_BEARISH: 10,
#                 CandlePattern.BULLISH: 7,
#                 CandlePattern.BEARISH: 7,
#                 CandlePattern.NEUTRAL: 3
#             }
#             score += pattern_strength_scores.get(candlestick_context.pattern_strength, 0)
#
#             # 3c. Pattern Confidence Score (0-10 points)
#             pattern_conf = candlestick_context.confidence_score
#             if pattern_conf >= 90:
#                 score += 10
#             elif pattern_conf >= 80:
#                 score += 8
#             elif pattern_conf >= 70:
#                 score += 6
#             elif pattern_conf >= 60:
#                 score += 4
#             elif pattern_conf >= 50:
#                 score += 2
#
#             # 4. Volume Confirmation Bonus (0-10 points)
#             if candlestick_context.with_volume:
#                 # Strong volume confirmation
#                 if candlestick_context.volume_ratio >= 2.0:
#                     score += 10
#                 elif candlestick_context.volume_ratio >= 1.5:
#                     score += 7
#                 elif candlestick_context.volume_ratio >= 1.2:
#                     score += 5
#                 elif candlestick_context.volume_ratio >= 1.0:
#                     score += 3
#
#             # 5. Pattern-Signal Alignment Bonus (0-10 points)
#             # Check if pattern direction aligns with signal
#             pattern_is_bullish = candlestick_context.pattern_strength in [
#                 CandlePattern.STRONG_BULLISH, CandlePattern.BULLISH
#             ]
#             pattern_is_bearish = candlestick_context.pattern_strength in [
#                 CandlePattern.STRONG_BEARISH, CandlePattern.BEARISH
#             ]
#
#             # Determine signal direction
#             signal_is_bullish = False
#             signal_is_bearish = False
#             if components:
#                 long_sum = sum(c.get('long', 0) for c in components.values())
#                 short_sum = sum(c.get('short', 0) for c in components.values())
#                 signal_is_bullish = long_sum > short_sum
#                 signal_is_bearish = short_sum > long_sum
#
#             # Award alignment bonus
#             if (pattern_is_bullish and signal_is_bullish) or \
#                     (pattern_is_bearish and signal_is_bearish):
#                 if candlestick_context.pattern_strength in [CandlePattern.STRONG_BULLISH,
#                                                             CandlePattern.STRONG_BEARISH]:
#                     score += 10  # Strong pattern-signal alignment
#                 else:
#                     score += 6  # Moderate pattern-signal alignment
#             elif candlestick_context.pattern_strength == CandlePattern.NEUTRAL:
#                 score += 3  # Neutral patterns don't conflict
#
#         # 6. Component Confluence Bonus (0-10 points)
#         if components:
#             total_components = len(components)
#             long_sum = sum(c.get('long', 0) for c in components.values())
#             short_sum = sum(c.get('short', 0) for c in components.values())
#
#             if long_sum != short_sum:
#                 primary_direction = "long" if long_sum > short_sum else "short"
#
#                 # Count strong agreements
#                 strong_agreements = 0
#                 for comp_scores in components.values():
#                     comp_diff = abs(comp_scores.get('long', 0) - comp_scores.get('short', 0))
#                     comp_direction = "long" if comp_scores.get('long', 0) > comp_scores.get('short', 0) else "short"
#
#                     if comp_direction == primary_direction and comp_diff > 30:
#                         strong_agreements += 1
#
#                 agreement_ratio = strong_agreements / max(total_components, 1)
#                 if agreement_ratio >= 0.7:
#                     score += 10
#                 elif agreement_ratio >= 0.5:
#                     score += 7
#                 elif agreement_ratio >= 0.3:
#                     score += 4
#
#         # 7. Apply Quality Penalties
#         penalty = 0
#
#         # Penalize very low confidence
#         if confidence < 30:
#             penalty += 20
#         elif confidence < 40:
#             penalty += 10
#
#         # Penalize pattern-signal conflicts
#         if candlestick_context:
#             pattern_is_bullish = candlestick_context.pattern_strength in [
#                 CandlePattern.STRONG_BULLISH, CandlePattern.BULLISH
#             ]
#             pattern_is_bearish = candlestick_context.pattern_strength in [
#                 CandlePattern.STRONG_BEARISH, CandlePattern.BEARISH
#             ]
#
#             if components:
#                 long_sum = sum(c.get('long', 0) for c in components.values())
#                 short_sum = sum(c.get('short', 0) for c in components.values())
#                 signal_is_bullish = long_sum > short_sum
#                 signal_is_bearish = short_sum > long_sum
#
#                 # Strong conflict penalty
#                 if (pattern_is_bullish and signal_is_bearish) or \
#                         (pattern_is_bearish and signal_is_bullish):
#                     if candlestick_context.pattern_strength in [CandlePattern.STRONG_BULLISH,
#                                                                 CandlePattern.STRONG_BEARISH]:
#                         penalty += 15  # Strong pattern conflicting with signal
#                     else:
#                         penalty += 8  # Moderate pattern conflicting with signal
#
#         # Penalize lack of volume confirmation on important patterns
#         if candlestick_context and candlestick_context.pattern_type in [
#             PatternType.BULLISH_ENGULFING, PatternType.BEARISH_ENGULFING,
#             PatternType.MORNING_STAR, PatternType.EVENING_STAR
#         ] and not candlestick_context.with_volume:
#             penalty += 5
#
#         # Penalize weak signal with no pattern
#         if signal_strength == "weak" and candlestick_context.pattern_type == PatternType.NONE:
#             penalty += 10
#
#         score = max(0, score - penalty)
#
#         # Determine Entry Quality based on final score (out of 100)
#         if score >= 85:
#             quality = EntryQuality.EXCELLENT
#         elif score >= 70:
#             quality = EntryQuality.GOOD
#         elif score >= 50:
#             quality = EntryQuality.FAIR
#         else:
#             quality = EntryQuality.POOR
#
#         # Cap score at 100
#         score = min(100.0, score)
#
#         return score, quality
#
#     def _convert_signal_strength(self, signal_strength: str) -> SignalStrength:
#         """Convert string signal strength to enum"""
#         mapping = {
#             "strong": SignalStrength.STRONG,
#             "moderate": SignalStrength.MODERATE,
#             "weak": SignalStrength.WEAK,
#             "no_signal": SignalStrength.NO_SIGNAL
#         }
#         return mapping.get(signal_strength, SignalStrength.NO_SIGNAL)