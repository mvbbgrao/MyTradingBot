import numpy as np
from datetime import datetime, time, timedelta
from typing import Optional, Dict, List, Tuple, Union
from enum import Enum
from dataclasses import dataclass
import logging
# Import here to avoid circular dependencies
from services.market_correlation_analyzer import MarketCorrelationAnalyzer, RelativeStrengthSignal
from services.gap_ib_analyzer import GapIBAnalyzer

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class SignalStrength(Enum):
    """Overall signal strength from combined analysis"""
    MAXIMUM = "Maximum Conviction"  # Both analyzers strongly bullish
    STRONG = "Strong Signal"  # Both positive, one strong
    MODERATE = "Moderate Signal"  # Both positive but moderate
    WEAK = "Weak Signal"  # Mixed signals
    NEUTRAL = "No Signal"  # No clear direction
    AVOID = "Avoid Entry"  # Negative signals


class EntryTiming(Enum):
    """When to enter based on combined signals"""
    IMMEDIATE = "Enter Immediately"
    WAIT_CONFIRMATION = "Wait for Confirmation"
    WAIT_PULLBACK = "Wait for Pullback"
    SCALE_IN = "Scale In Position"
    NO_ENTRY = "No Entry"


@dataclass
class CombinedAnalysis:
    """Combined analysis from both analyzers"""
    timestamp: datetime
    ticker: str

    # Market Correlation Results (Simplified - no OR/Gap here)
    correlation_score: float
    relative_strength_signal: str  # From RelativeStrengthSignal enum
    vwap_relative_distance: float
    supertrend_alignment: str
    momentum_score: float
    volume_score: float
    volatility_regime: str
    volatility_trend: str

    # Gap-IB Results (All gap and OR analysis here)
    gap_type: str
    gap_percent: float
    gap_filled: bool
    ib_breakout_type: str
    ib_breakout_strength: float
    ib_position: str  # "above", "within", "below"
    pattern_identified: str
    pattern_quality: str
    pattern_confidence: float

    # Combined Metrics
    combined_score: float
    signal_strength: SignalStrength
    entry_timing: EntryTiming
    confidence_level: float

    # Trading Decision
    entry_decision: bool
    entry_price: Optional[float]
    stop_loss: Optional[float]
    initial_target: Optional[float]
    position_size_pct: float
    risk_reward_ratio: Optional[float]

    # Reasoning
    bullish_factors: List[str]
    bearish_factors: List[str]
    key_levels: Dict[str, float]
    notes: str


@dataclass
class RiskParameters:
    """Risk management parameters"""
    max_position_size: float = 1.0  # Maximum position size as fraction
    base_risk_per_trade: float = 0.02  # 2% risk per trade
    scale_in_increments: int = 3  # Number of scale-in levels
    atr_stop_multiplier: float = 2.0  # ATR multiplier for stops
    min_risk_reward: float = 1.5  # Minimum R:R ratio


class MasterAnalyzer:
    """
    Master analyzer combining Market Correlation and Gap-IB Analysis
    Updated to work with simplified MarketCorrelationAnalyzer
    """

    # Weight allocation for different components
    COMPONENT_WEIGHTS = {
        'market_correlation': 0.50,  # Increased weight since it has core indicators
        'gap_ib': 0.35,  # Gap and IB patterns
        'convergence': 0.15  # Signal convergence bonus
    }

    # Signal convergence matrix
    # Comprehensive Signal Convergence Matrix
    # MarketCorrelation signals: BEST, BETTER, GOOD, NEUTRAL, POOR, BAD, WORST
    # GapIB qualities: PREMIUM, EXCELLENT, GOOD, NEUTRAL, POOR, AVOID
    CONVERGENCE_MATRIX = {
        # BEST combinations (strongest MC signal)
        ('BEST', 'PREMIUM'): SignalStrength.MAXIMUM,
        ('BEST', 'EXCELLENT'): SignalStrength.MAXIMUM,
        ('BEST', 'GOOD'): SignalStrength.STRONG,
        ('BEST', 'NEUTRAL'): SignalStrength.MODERATE,
        ('BEST', 'POOR'): SignalStrength.WEAK,
        ('BEST', 'AVOID'): SignalStrength.WEAK,

        # BETTER combinations
        ('BETTER', 'PREMIUM'): SignalStrength.STRONG,
        ('BETTER', 'EXCELLENT'): SignalStrength.STRONG,
        ('BETTER', 'GOOD'): SignalStrength.MODERATE,
        ('BETTER', 'NEUTRAL'): SignalStrength.MODERATE,
        ('BETTER', 'POOR'): SignalStrength.WEAK,
        ('BETTER', 'AVOID'): SignalStrength.WEAK,

        # GOOD combinations
        ('GOOD', 'PREMIUM'): SignalStrength.STRONG,  # This was missing
        ('GOOD', 'EXCELLENT'): SignalStrength.MODERATE,
        ('GOOD', 'GOOD'): SignalStrength.MODERATE,
        ('GOOD', 'NEUTRAL'): SignalStrength.WEAK,
        ('GOOD', 'POOR'): SignalStrength.WEAK,
        ('GOOD', 'AVOID'): SignalStrength.NEUTRAL,

        # NEUTRAL combinations
        ('NEUTRAL', 'PREMIUM'): SignalStrength.MODERATE,
        ('NEUTRAL', 'EXCELLENT'): SignalStrength.MODERATE,
        ('NEUTRAL', 'GOOD'): SignalStrength.WEAK,
        ('NEUTRAL', 'NEUTRAL'): SignalStrength.NEUTRAL,
        ('NEUTRAL', 'POOR'): SignalStrength.NEUTRAL,
        ('NEUTRAL', 'AVOID'): SignalStrength.AVOID,

        # POOR combinations
        ('POOR', 'PREMIUM'): SignalStrength.WEAK,
        ('POOR', 'EXCELLENT'): SignalStrength.WEAK,
        ('POOR', 'GOOD'): SignalStrength.NEUTRAL,
        ('POOR', 'NEUTRAL'): SignalStrength.NEUTRAL,
        ('POOR', 'POOR'): SignalStrength.AVOID,
        ('POOR', 'AVOID'): SignalStrength.AVOID,

        # BAD combinations
        ('BAD', 'PREMIUM'): SignalStrength.NEUTRAL,
        ('BAD', 'EXCELLENT'): SignalStrength.NEUTRAL,
        ('BAD', 'GOOD'): SignalStrength.NEUTRAL,
        ('BAD', 'NEUTRAL'): SignalStrength.AVOID,
        ('BAD', 'POOR'): SignalStrength.AVOID,
        ('BAD', 'AVOID'): SignalStrength.AVOID,

        # WORST combinations (weakest MC signal)
        ('WORST', 'PREMIUM'): SignalStrength.WEAK,
        ('WORST', 'EXCELLENT'): SignalStrength.NEUTRAL,
        ('WORST', 'GOOD'): SignalStrength.NEUTRAL,
        ('WORST', 'NEUTRAL'): SignalStrength.AVOID,
        ('WORST', 'POOR'): SignalStrength.AVOID,
        ('WORST', 'AVOID'): SignalStrength.AVOID,
    }

    def __init__(self,
                 market_analyzer=None,
                 gap_ib_analyzer=None,
                 risk_params: RiskParameters = None):
        """
        Initialize with existing analyzer instances or create new ones
        """
        # Import here to avoid circular dependencies

        self.market_analyzer = market_analyzer or MarketCorrelationAnalyzer()
        self.gap_ib_analyzer = gap_ib_analyzer or GapIBAnalyzer()
        self.risk_params = risk_params or RiskParameters()

    def analyze(self,
                ticker: str,
                asset_candles: List,
                spy_candles: List,
                previous_asset_close: float,
                previous_spy_close: float,
                run_market_correlation: bool = True,
                mc : Tuple[bool, bool, RelativeStrengthSignal, float] = None,
                report_bag: dict = None) -> CombinedAnalysis:
        """
        Perform comprehensive analysis combining both analyzers
        """

        if report_bag is None:
            report_bag = {}

        # 1. Run Market Correlation Analysis (simplified version)
        if run_market_correlation:
            mc_entry, mc_high_confidence, mc_signal, mc_vwap_distance, mc_snapshot = self.market_analyzer.check_entry_conditions(
                ticker=ticker,
                candles_15min=asset_candles,
                spy_candles_15min=spy_candles,
                report_bag=report_bag
            )
        else:
            mc_entry, mc_high_confidence, mc_signal, mc_vwap_distance = mc[0], mc[1], mc[2], mc[3]

        # Extract detailed market correlation metrics from report_bag
        mc_analysis = report_bag.get('rs_analysis', {})
        correlation_data = mc_analysis.get('correlation', {})
        volatility_data = mc_analysis.get('volatility', {})

        # 2. Run Gap-IB Analysis (handles all gap and OR analysis)
        # Extract volatility info for Gap-IB analyzer
        asset_atr = self.market_analyzer._calculate_atr(asset_candles) if asset_candles else 0
        asset_price = asset_candles[-1].close if asset_candles else 1
        atr_percent = (asset_atr / asset_price * 100) if asset_price > 0 else 2.0

        gap_ib_analysis = self.gap_ib_analyzer.analyze(
            ticker=ticker,
            asset_candles=asset_candles,
            spy_candles=spy_candles,
            previous_asset_close=previous_asset_close,
            previous_spy_close=previous_spy_close,
            avg_volume=asset_candles[-1].volume * 26 if asset_candles else None,  # Estimate daily volume
            atr_percent=atr_percent,
            has_catalyst=False  # Could be passed as parameter
        )

        # 3. Calculate convergence score
        convergence_score = self._calculate_convergence(
            mc_signal=mc_signal,
            mc_entry=mc_entry,
            gap_ib_pattern_quality=gap_ib_analysis.pattern.pattern_quality,
            gap_ib_score=gap_ib_analysis.composite_score
        )

        # 4. Determine signal strength
        signal_strength = self._determine_signal_strength(
            mc_signal.name if mc_signal else "NEUTRAL",
            gap_ib_analysis.pattern.pattern_quality.name if gap_ib_analysis.pattern else "NEUTRAL"
        )

        # 5. Calculate combined score
        combined_score = self._calculate_combined_score(
            mc_score=mc_analysis.get('composite', 0),
            gap_ib_score=gap_ib_analysis.composite_score,
            convergence_score=convergence_score
        )

        # 6. Determine entry timing
        entry_timing = self._determine_entry_timing(
            signal_strength=signal_strength,
            gap_filled=gap_ib_analysis.gap_analysis.gap_filled if gap_ib_analysis.gap_analysis else False,
            ib_breakout=gap_ib_analysis.ib_analysis.breakout_type if gap_ib_analysis.ib_analysis else None,
            volatility_regime=volatility_data.get('asset_regime', 'normal')
        )

        # 7. Calculate confidence level
        confidence_level = self._calculate_confidence(
            mc_confidence=mc_analysis.get('confidence', 0),
            gap_ib_confidence=gap_ib_analysis.pattern.confidence if gap_ib_analysis.pattern else 0,
            convergence_score=convergence_score
        )

        # 8. Generate trading decision
        trading_decision = self._generate_trading_decision(
            signal_strength=signal_strength,
            entry_timing=entry_timing,
            confidence_level=confidence_level,
            combined_score=combined_score,
            gap_ib_analysis=gap_ib_analysis,
            current_price=asset_candles[-1].close if asset_candles else 0,
            atr=asset_atr
        )

        # 9. Identify bullish and bearish factors
        bullish_factors, bearish_factors = self._identify_factors(
            mc_signal=mc_signal,
            mc_components=mc_analysis.get('components', {}),
            gap_ib_analysis=gap_ib_analysis,
            volatility_data=volatility_data,
            correlation_data=correlation_data
        )

        # 10. Identify key levels
        key_levels = self._identify_key_levels(
            gap_ib_analysis=gap_ib_analysis,
            asset_candles=asset_candles,
            report_bag=report_bag
        )

        # Create comprehensive analysis result
        return CombinedAnalysis(
            timestamp=datetime.now(),
            ticker=ticker,

            # Market Correlation Results (simplified)
            correlation_score=correlation_data.get('value', 0),
            relative_strength_signal=mc_signal.name if mc_signal else "NEUTRAL",
            vwap_relative_distance=mc_vwap_distance,
            supertrend_alignment=mc_analysis.get('supertrend_alignment', "MIXED"),
            momentum_score=mc_analysis.get('components', {}).get('momentum', 0),
            volume_score=mc_analysis.get('components', {}).get('volume', 0),
            volatility_regime=volatility_data.get('asset_regime', 'normal'),
            volatility_trend=volatility_data.get('trend', 'stable'),

            # Gap-IB Results (all gap and OR analysis)
            gap_type=gap_ib_analysis.gap_analysis.gap_type.value if gap_ib_analysis.gap_analysis else "No Gap",
            gap_percent=gap_ib_analysis.gap_analysis.gap_percent if gap_ib_analysis.gap_analysis else 0,
            gap_filled=gap_ib_analysis.gap_analysis.gap_filled if gap_ib_analysis.gap_analysis else False,
            ib_breakout_type=gap_ib_analysis.ib_analysis.breakout_type.value if gap_ib_analysis.ib_analysis else "Within Range",
            ib_breakout_strength=gap_ib_analysis.ib_analysis.breakout_strength if gap_ib_analysis.ib_analysis else 0,
            ib_position=gap_ib_analysis.ib_analysis.current_position if gap_ib_analysis.ib_analysis else "within",
            pattern_identified=gap_ib_analysis.pattern.pattern_name if gap_ib_analysis.pattern else "NO_PATTERN",
            pattern_quality=gap_ib_analysis.pattern.pattern_quality.value if gap_ib_analysis.pattern else "Neutral",
            pattern_confidence=gap_ib_analysis.pattern.confidence if gap_ib_analysis.pattern else 0,

            # Combined Metrics
            combined_score=combined_score,
            signal_strength=signal_strength,
            entry_timing=entry_timing,
            confidence_level=confidence_level,

            # Trading Decision
            entry_decision=trading_decision['entry'],
            entry_price=trading_decision['entry_price'],
            stop_loss=trading_decision['stop_loss'],
            initial_target=trading_decision['target'],
            position_size_pct=trading_decision['position_size'],
            risk_reward_ratio=trading_decision['risk_reward'],

            # Reasoning
            bullish_factors=bullish_factors,
            bearish_factors=bearish_factors,
            key_levels=key_levels,
            notes=self._generate_notes(signal_strength, entry_timing, bullish_factors, bearish_factors)
        )

    def _calculate_convergence(self, mc_signal, mc_entry: bool,
                               gap_ib_pattern_quality, gap_ib_score: float) -> float:
        """Calculate convergence between the two analyzers"""
        convergence = 0.0

        # Check directional agreement
        mc_bullish = mc_entry and mc_signal.value > 0 if mc_signal else False
        gap_ib_bullish = gap_ib_score > 0

        if mc_bullish and gap_ib_bullish:
            convergence = 0.7
            # Boost for strong signals
            if mc_signal.value >= 2 and gap_ib_pattern_quality.value in ["Premium Setup", "Excellent Setup"]:
                convergence = 1.0
        elif mc_bullish or gap_ib_bullish:
            convergence = 0.3
        elif not mc_bullish and not gap_ib_bullish:
            convergence = -0.7
        else:
            convergence = 0.0

        return convergence

    def _determine_signal_strength(self, mc_signal: str, gap_ib_quality: str) -> SignalStrength:
        """Determine overall signal strength from both analyzers"""
        # Use convergence matrix
        key = (mc_signal, gap_ib_quality)

        # Check direct match
        if key in self.CONVERGENCE_MATRIX:
            return self.CONVERGENCE_MATRIX[key]

        # Check reverse (some patterns are symmetric)
        reverse_key = (gap_ib_quality, mc_signal)
        if reverse_key in self.CONVERGENCE_MATRIX:
            return self.CONVERGENCE_MATRIX[reverse_key]

        # Default logic if not in matrix
        if mc_signal in ["BEST", "BETTER"] and gap_ib_quality in ["PREMIUM", "EXCELLENT"]:
            return SignalStrength.STRONG
        elif mc_signal == "NEUTRAL" or gap_ib_quality == "NEUTRAL":
            return SignalStrength.NEUTRAL
        else:
            return SignalStrength.WEAK

    def _calculate_combined_score(self, mc_score: float, gap_ib_score: float,
                                  convergence_score: float) -> float:
        """Calculate weighted combined score"""
        combined = (
                mc_score * self.COMPONENT_WEIGHTS['market_correlation'] +
                gap_ib_score * self.COMPONENT_WEIGHTS['gap_ib'] +
                convergence_score * self.COMPONENT_WEIGHTS['convergence']
        )
        return float(np.clip(combined, -1.0, 1.0))

    def _determine_entry_timing(self, signal_strength: SignalStrength,
                                gap_filled: bool, ib_breakout,
                                volatility_regime: str) -> EntryTiming:
        """Determine optimal entry timing based on conditions"""

        if signal_strength == SignalStrength.MAXIMUM:
            return EntryTiming.IMMEDIATE
        elif signal_strength == SignalStrength.STRONG:
            if ib_breakout and "STRONG_BREAKOUT" in str(ib_breakout):
                return EntryTiming.IMMEDIATE
            else:
                return EntryTiming.WAIT_CONFIRMATION
        elif signal_strength == SignalStrength.MODERATE:
            if volatility_regime in ["high", "extreme"]:
                return EntryTiming.SCALE_IN
            elif gap_filled:
                return EntryTiming.WAIT_PULLBACK
            else:
                return EntryTiming.WAIT_CONFIRMATION
        elif signal_strength in [SignalStrength.WEAK, SignalStrength.NEUTRAL, SignalStrength.AVOID]:
            return EntryTiming.NO_ENTRY
        else:
            return EntryTiming.NO_ENTRY

    def _calculate_confidence(self, mc_confidence: float, gap_ib_confidence: float,
                              convergence_score: float) -> float:
        """Calculate overall confidence level"""
        # Weight the confidences
        base_confidence = (mc_confidence * 0.5 + gap_ib_confidence * 0.35)

        # Adjust based on convergence
        if convergence_score > 0.7:
            confidence = min(1.0, base_confidence * 1.2)
        elif convergence_score < -0.3:
            confidence = base_confidence * 0.7
        else:
            confidence = base_confidence + (convergence_score * 0.15)

        return float(np.clip(confidence, 0.0, 1.0))

    def _generate_trading_decision(self, signal_strength: SignalStrength,
                                   entry_timing: EntryTiming,
                                   confidence_level: float,
                                   combined_score: float,
                                   gap_ib_analysis,
                                   current_price: float,
                                   atr: float) -> Dict:
        """Generate specific trading decision with entry, stop, and target"""

        decision = {
            'entry': False,
            'entry_price': None,
            'stop_loss': None,
            'target': None,
            'position_size': 0,
            'risk_reward': None
        }

        # Check for entry
        if (entry_timing != EntryTiming.NO_ENTRY and
                combined_score > 0.2 and
                confidence_level > 0.5):

            decision['entry'] = True

            # Use Gap-IB levels if available, otherwise calculate from ATR
            if (gap_ib_analysis.pattern and
                    gap_ib_analysis.pattern.entry_price):

                decision['entry_price'] = gap_ib_analysis.pattern.entry_price
                decision['stop_loss'] = gap_ib_analysis.pattern.stop_price
                decision['target'] = gap_ib_analysis.pattern.target_price

            else:
                # Fallback calculation
                decision['entry_price'] = current_price
                decision['stop_loss'] = current_price - (atr * self.risk_params.atr_stop_multiplier)
                decision['target'] = current_price + (atr * self.risk_params.atr_stop_multiplier * 2)

            # Calculate risk-reward
            if decision['stop_loss'] and decision['target']:
                risk = abs(decision['entry_price'] - decision['stop_loss'])
                reward = abs(decision['target'] - decision['entry_price'])
                decision['risk_reward'] = reward / risk if risk > 0 else 0

            # Position sizing based on confidence and signal strength
            if signal_strength == SignalStrength.MAXIMUM:
                decision['position_size'] = 1.0 * self.risk_params.max_position_size
            elif signal_strength == SignalStrength.STRONG:
                decision['position_size'] = 0.75 * self.risk_params.max_position_size
            elif signal_strength == SignalStrength.MODERATE:
                decision['position_size'] = 0.5 * self.risk_params.max_position_size
            else:
                decision['position_size'] = 0.25 * self.risk_params.max_position_size

            # Adjust for confidence
            decision['position_size'] *= confidence_level

        return decision

    def _identify_factors(self, mc_signal, mc_components: Dict,
                          gap_ib_analysis, volatility_data: Dict,
                          correlation_data: Dict) -> Tuple[List[str], List[str]]:
        """Identify bullish and bearish factors"""

        bullish_factors = []
        bearish_factors = []

        # Market Correlation factors
        if mc_signal and mc_signal.value > 0:
            bullish_factors.append(f"Relative Strength: {mc_signal.name}")
        elif mc_signal and mc_signal.value < 0:
            bearish_factors.append(f"Relative Weakness: {mc_signal.name}")

        # Component analysis
        for component, score in mc_components.items():
            if score > 0.5:
                bullish_factors.append(f"Strong {component}: {score:.2f}")
            elif score < -0.5:
                bearish_factors.append(f"Weak {component}: {score:.2f}")

        # Gap-IB factors
        if gap_ib_analysis.gap_analysis:
            if "UP" in gap_ib_analysis.gap_analysis.gap_type.name:
                if not gap_ib_analysis.gap_analysis.gap_filled:
                    bullish_factors.append(f"Gap up holding: {gap_ib_analysis.gap_analysis.gap_percent:.1f}%")
                else:
                    bearish_factors.append("Gap up filled")
            elif "DOWN" in gap_ib_analysis.gap_analysis.gap_type.name:
                if gap_ib_analysis.gap_analysis.gap_filled:
                    bullish_factors.append("Gap down filled (reversal)")
                else:
                    bearish_factors.append(f"Gap down holding: {gap_ib_analysis.gap_analysis.gap_percent:.1f}%")

        if gap_ib_analysis.ib_analysis:
            if "BREAKOUT_UP" in gap_ib_analysis.ib_analysis.breakout_type.name:
                bullish_factors.append(f"IB breakout up: {gap_ib_analysis.ib_analysis.breakout_strength:.1f}x")
            elif "BREAKOUT_DOWN" in gap_ib_analysis.ib_analysis.breakout_type.name:
                bearish_factors.append(f"IB breakdown: {gap_ib_analysis.ib_analysis.breakout_strength:.1f}x")

        # Pattern quality
        if gap_ib_analysis.pattern:
            if gap_ib_analysis.pattern.pattern_quality.value in ["Premium Setup", "Excellent Setup"]:
                bullish_factors.append(f"Pattern: {gap_ib_analysis.pattern.pattern_name}")
            elif gap_ib_analysis.pattern.pattern_quality.value == "Avoid":
                bearish_factors.append(f"Bearish Pattern: {gap_ib_analysis.pattern.pattern_name}")

        # Volatility factors
        if volatility_data.get('trend') == 'decreasing':
            bullish_factors.append("Volatility contracting")
        elif volatility_data.get('asset_regime') == 'extreme':
            bearish_factors.append("Extreme volatility")

        # Correlation factors
        if correlation_data.get('value', 0) < 0.3:
            bullish_factors.append("Low correlation (independent)")
        elif correlation_data.get('value', 0) > 0.9:
            bearish_factors.append("High correlation (no alpha)")

        return bullish_factors, bearish_factors

    def _identify_key_levels(self, gap_ib_analysis, asset_candles: List,
                             report_bag: Dict) -> Dict[str, float]:
        """Identify key price levels for trading"""

        levels = {}

        if asset_candles:
            current_price = asset_candles[-1].close
            levels['current_price'] = current_price

        if gap_ib_analysis.gap_analysis:
            levels['gap_high'] = gap_ib_analysis.gap_analysis.gap_high
            levels['gap_low'] = gap_ib_analysis.gap_analysis.gap_low

        if gap_ib_analysis.ib_analysis:
            levels['ib_high'] = gap_ib_analysis.ib_analysis.ib_high
            levels['ib_low'] = gap_ib_analysis.ib_analysis.ib_low
            levels['ib_midpoint'] = gap_ib_analysis.ib_analysis.ib_midpoint

        # Add VWAP if available
        if asset_candles and hasattr(asset_candles[-1], 'vwap'):
            levels['vwap'] = asset_candles[-1].vwap

        # Add SuperTrend if available
        if asset_candles and hasattr(asset_candles[-1], 'tsl'):
            levels['supertrend'] = asset_candles[-1].tsl

        return levels

    def _generate_notes(self, signal_strength: SignalStrength,
                        entry_timing: EntryTiming,
                        bullish_factors: List[str],
                        bearish_factors: List[str]) -> str:
        """Generate comprehensive notes about the trade setup"""

        notes = f"Signal: {signal_strength.value}, Timing: {entry_timing.value}. "

        if len(bullish_factors) > len(bearish_factors):
            notes += f"Bullish bias with {len(bullish_factors)} positive factors. "
        elif len(bearish_factors) > len(bullish_factors):
            notes += f"Bearish bias with {len(bearish_factors)} negative factors. "
        else:
            notes += "Mixed signals, proceed with caution. "

        if signal_strength == SignalStrength.MAXIMUM:
            notes += "HIGHEST CONVICTION SETUP - Both analyzers strongly aligned. "
        elif signal_strength == SignalStrength.AVOID:
            notes += "AVOID - Multiple bearish signals detected. "

        if entry_timing == EntryTiming.SCALE_IN:
            notes += "Consider scaling into position due to volatility. "
        elif entry_timing == EntryTiming.WAIT_PULLBACK:
            notes += "Wait for pullback to key support for better entry. "

        return notes

    def get_quick_decision(self, analysis: CombinedAnalysis) -> str:
        """Get a quick, actionable decision from the analysis"""

        if not analysis.entry_decision:
            return "NO ENTRY - Conditions not met"

        if analysis.signal_strength == SignalStrength.MAXIMUM:
            return f"STRONG BUY @ {analysis.entry_price:.2f} | Stop: {analysis.stop_loss:.2f} | Target: {analysis.initial_target:.2f} | Size: {analysis.position_size_pct:.0%}"
        elif analysis.signal_strength == SignalStrength.STRONG:
            return f"BUY @ {analysis.entry_price:.2f} | Stop: {analysis.stop_loss:.2f} | Target: {analysis.initial_target:.2f} | Size: {analysis.position_size_pct:.0%}"
        elif analysis.signal_strength == SignalStrength.MODERATE:
            return f"CAUTIOUS BUY @ {analysis.entry_price:.2f} | Stop: {analysis.stop_loss:.2f} | Size: {analysis.position_size_pct:.0%}"
        else:
            return "WAIT - Insufficient signal strength"


def run_master_analysis(ticker: str, asset_candles: List, spy_candles: List,
                        previous_asset_close: float, previous_spy_close: float):
    """
    Example usage of the Master Analyzer with simplified market correlation
    """
    # Initialize the master analyzer
    master = MasterAnalyzer()

    # Run comprehensive analysis
    analysis = master.analyze(
        ticker=ticker,
        asset_candles=asset_candles,
        spy_candles=spy_candles,
        previous_asset_close=previous_asset_close,
        previous_spy_close=previous_spy_close
    )

    # Get quick decision
    decision = master.get_quick_decision(analysis)

    # Log results
    logger.info(f"\n{'=' * 60}")
    logger.info(f"MASTER ANALYSIS FOR {ticker}")
    logger.info(f"{'=' * 60}")
    logger.info(f"Combined Score: {analysis.combined_score:.2f}")
    logger.info(f"Signal Strength: {analysis.signal_strength.value}")
    logger.info(f"Confidence: {analysis.confidence_level:.1%}")
    logger.info(f"Entry Timing: {analysis.entry_timing.value}")
    logger.info(f"\nDECISION: {decision}")

    if analysis.entry_decision:
        logger.info(f"\nEntry: ${analysis.entry_price:.2f}")
        logger.info(f"Stop: ${analysis.stop_loss:.2f}")
        logger.info(f"Target: ${analysis.initial_target:.2f}")
        logger.info(f"Risk/Reward: {analysis.risk_reward_ratio:.2f}")
        logger.info(f"Position Size: {analysis.position_size_pct:.1%}")

    # Market Correlation Details
    logger.info(f"\n--- MARKET CORRELATION ---")
    logger.info(f"Relative Strength: {analysis.relative_strength_signal}")
    logger.info(f"VWAP Distance: {analysis.vwap_relative_distance:.2f}%")
    logger.info(f"Volatility: {analysis.volatility_regime} ({analysis.volatility_trend})")
    logger.info(f"Correlation: {analysis.correlation_score:.2f}")

    # Gap-IB Details
    logger.info(f"\n--- GAP & IB ANALYSIS ---")
    logger.info(f"Gap: {analysis.gap_type} ({analysis.gap_percent:.2f}%)")
    logger.info(f"Gap Filled: {analysis.gap_filled}")
    logger.info(f"IB Position: {analysis.ib_position}")
    logger.info(f"IB Breakout: {analysis.ib_breakout_type}")
    logger.info(f"Pattern: {analysis.pattern_identified} ({analysis.pattern_quality})")

    logger.info(f"\nBullish Factors ({len(analysis.bullish_factors)}):")
    for factor in analysis.bullish_factors:
        logger.info(f"  + {factor}")

    logger.info(f"\nBearish Factors ({len(analysis.bearish_factors)}):")
    for factor in analysis.bearish_factors:
        logger.info(f"  - {factor}")

    logger.info(f"\nKey Levels:")
    for level, price in analysis.key_levels.items():
        logger.info(f"  {level}: ${price:.2f}")

    logger.info(f"\nNotes: {analysis.notes}")
    logger.info(f"{'=' * 60}\n")

    return analysis
