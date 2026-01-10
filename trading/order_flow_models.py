from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Any
from enum import Enum
from services.candle_models import ZigZagSignalType, MMR


# ===================== Enums & DTOs =====================

class SignalStrength(Enum):
    NO_SIGNAL = 0
    WEAK = 1
    MODERATE = 2
    STRONG = 3
    VERY_STRONG = 4


class EntryQuality(Enum):
    EXCELLENT = 3
    GOOD = 2
    FAIR = 1
    POOR = 0


@dataclass
class OFSBaseScore:
    """Comprehensive trade scoring output"""
    entry_quality_score: float  # 0-100
    long_score: float  # 0-100
    short_score: float  # 0-100
    net_score: float  # -100 to +100 (positive = long bias, negative = short bias)
    confidence: float  # 0-100

    # Component scores breakdown
    components: Dict[str, Dict[str, float]]  # pattern_type -> {'long': score, 'short': score}

    # Trade quality metrics
    signal_strength: SignalStrength  # "strong", "moderate", "weak", "no_signal"
    entry_quality: EntryQuality  # "excellent", "good", "fair", "poor"
    risk_reward: float  # Risk/reward ratio

    # Recommendations
    primary_direction: str  # "long", "short", "neutral"
    position_size: str  # "full", "half", "quarter", "none"
    entry_strategy: str  # Specific entry recommendation
    stop_strategy: str  # Stop loss recommendation
    target_strategy: str  # Target recommendation

    def to_dict(self) -> Dict[str, Any]:
        return {
            'entry_quality_score': round(self.entry_quality_score, 1),
            'long_score': round(self.long_score, 1),
            'short_score': round(self.short_score, 1),
            'net_score': round(self.net_score, 1),
            'confidence': round(self.confidence, 1),
            'signal_strength': self.signal_strength.name,  # normalized enum serialization
            'entry_quality': self.entry_quality.name,  # normalized enum serialization
            'risk_reward': round(self.risk_reward, 2),
            'primary_direction': self.primary_direction,
            'position_size': self.position_size,
            'entry_strategy': self.entry_strategy,
            'stop_strategy': self.stop_strategy,
            'target_strategy': self.target_strategy,
            'components': self.components,
        }

    def write_to(self, integ_notes: List[str]) -> None:
        """
        Append key trade score fields as formatted strings to the provided notes list.
        """
        integ_notes.append(f"[OFS] entry_quality_score: {self.entry_quality_score:.1f}")
        integ_notes.append(f"[OFS] long_score: {self.long_score:.1f}")
        integ_notes.append(f"[OFS] short_score: {self.short_score:.1f}")
        integ_notes.append(f"[OFS] net_score: {self.net_score:.1f}")
        integ_notes.append(f"[OFS] confidence: {self.confidence:.1f}")
        integ_notes.append(f"[OFS] signal_strength: {self.signal_strength.name}")
        integ_notes.append(f"[OFS] entry_quality: {self.entry_quality.name}")
        integ_notes.append(f"[OFS] risk_reward: {self.risk_reward:.2f}")
        integ_notes.append(f"[OFS] primary_direction: {self.primary_direction}")
        integ_notes.append(f"[OFS] position_size: {self.position_size}")
        integ_notes.append(f"[OFS] entry_strategy: {self.entry_strategy}")
        integ_notes.append(f"[OFS] stop_strategy: {self.stop_strategy}")
        integ_notes.append(f"[OFS] target_strategy: {self.target_strategy}")

class OrderFlowPattern(Enum):
    INVALID = "invalid"
    MICROSTRUCTURE_BULLISH = "microstructure_bullish"
    MICROSTRUCTURE_BEARISH = "microstructure_bearish"
    BUYING_ABSORPTION = "buying_absorption"
    SELLING_ABSORPTION = "selling_absorption"
    NEUTRAL_ABSORPTION = "neutral_absorption"
    BULLISH_DIVERGENCE = "bullish_divergence"
    BEARISH_DIVERGENCE = "bearish_divergence"
    POSITIVE_DELTA = "positive_delta"
    NEGATIVE_DELTA = "negative_delta"
    NEUTRAL = "neutral"


class OrderFlowSignal(Enum):
    CONTINUATION_BULLISH = "bullish_continuation_likely"
    CONTINUATION_BEARISH = "bearish_continuation_likely"
    REVERSAL_BULLISH = "bullish_reversal_likely"
    REVERSAL_BEARISH = "bearish_reversal_likely"
    ABSORPTION_BULLISH = "potential_bullish_move_after_absorption"
    ABSORPTION_BEARISH = "potential_bearish_move_after_absorption"
    BIAS_BULLISH = "bullish_bias_maintained"
    BIAS_BEARISH = "bearish_bias_maintained"
    RANGE_BOUND = "range_bound_action"
    INSUFFICIENT_DATA = "insufficient_data"


class OrderFlowPsychology(Enum):
    BUYERS_CONTROL = "buyers_in_control"
    SELLERS_CONTROL = "sellers_in_control"
    BALANCED = "balanced_order_flow"
    ABSORPTION_BUYERS = "buyers_absorbing_selling_pressure"
    ABSORPTION_SELLERS = "sellers_absorbing_buying_pressure"
    INDECISION = "market_indecision"
    INSUFFICIENT_DATA = "insufficient_data"


class OrderFlowDirection(Enum):
    BULLISH = "bullish"
    BEARISH = "bearish"
    NEUTRAL = "neutral"


class OrderFlowStrength(Enum):
    STRONG = "Strong"
    MODERATE = "Moderate"
    WEAK = "Weak"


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


@dataclass
class BaseFlowAnalysisResult:
    pattern: str
    psychology: str
    signal: str
    direction: str
    strength: str
    micro_confidence: int
    absorption_type: str
    absorption_strength: int
    divergence_type: str
    divergence_strength: int
    delta_confidence: float = 0.0
    momentum_score: float = 0.0
    volume_profile: Optional[Dict[str, Any]] = None
    order_flow_imbalance: Optional[Dict[str, Any]] = None

    @classmethod
    def from_enums(
            cls,
            pattern: OrderFlowPattern,
            psychology: OrderFlowPsychology,
            signal: OrderFlowSignal,
            direction: OrderFlowDirection,
            strength: OrderFlowStrength,
            micro_confidence: int = 0,
            absorption_type: str = "none",
            absorption_strength: int = 0,
            divergence_type: str = "none",
            divergence_strength: int = 0,
            delta_confidence: float = 0.0,
            momentum_score: float = 0.0,
            volume_profile: Optional[Dict[str, Any]] = None,
            order_flow_imbalance: Optional[Dict[str, Any]] = None
    ) -> 'BaseFlowAnalysisResult':
        return cls(
            pattern=pattern.value,
            psychology=psychology.value,
            signal=signal.value,
            direction=direction.value,
            strength=strength.value,
            micro_confidence=micro_confidence,
            absorption_type=absorption_type,
            absorption_strength=absorption_strength,
            divergence_type=divergence_type,
            divergence_strength=divergence_strength,
            delta_confidence=round(delta_confidence, 2),
            momentum_score=round(momentum_score, 2),
            volume_profile=volume_profile,
            order_flow_imbalance=order_flow_imbalance
        )

    def to_dict(self) -> Dict[str, Any]:
        result: Dict[str, Any] = {
            'pattern': self.pattern,
            'psychology': self.psychology,
            'signal': self.signal,
            'direction': self.direction,
            'strength': self.strength,
            'micro_confidence': self.micro_confidence,
            'absorption_type': self.absorption_type,
            'absorption_strength': self.absorption_strength,
            'divergence_type': self.divergence_type,
            'divergence_strength': self.divergence_strength,
            'delta_confidence': round(self.delta_confidence, 1),
            'momentum_score': round(self.momentum_score, 2)
        }
        if self.volume_profile is not None:
            result['volume_profile'] = self.volume_profile
        if self.order_flow_imbalance is not None:
            result['order_flow_imbalance'] = self.order_flow_imbalance
        return result

    def get_trading_recommendation(self) -> str:
        """Generate human-readable trading recommendation"""
        if self.signal == OrderFlowSignal.INSUFFICIENT_DATA.value:
            return "Insufficient data for analysis"

        conf = float(self.delta_confidence)
        confidence_desc = "high" if conf >= 70 else "moderate" if conf >= 50 else "low"

        action = {
            OrderFlowSignal.CONTINUATION_BULLISH.value: f"Consider long positions ({confidence_desc} confidence)",
            OrderFlowSignal.CONTINUATION_BEARISH.value: f"Consider short positions ({confidence_desc} confidence)",
            OrderFlowSignal.REVERSAL_BULLISH.value: f"Potential bullish reversal - watch for long entry ({confidence_desc} confidence)",
            OrderFlowSignal.REVERSAL_BEARISH.value: f"Potential bearish reversal - watch for short entry ({confidence_desc} confidence)",
            OrderFlowSignal.ABSORPTION_BULLISH.value: f"Buyers absorbing selling - potential long setup ({confidence_desc} confidence)",
            OrderFlowSignal.ABSORPTION_BEARISH.value: f"Sellers absorbing buying - potential short setup ({confidence_desc} confidence)",
            OrderFlowSignal.BIAS_BULLISH.value: f"Bullish bias maintained - favor longs ({confidence_desc} confidence)",
            OrderFlowSignal.BIAS_BEARISH.value: f"Bearish bias maintained - favor shorts ({confidence_desc} confidence)",
            OrderFlowSignal.RANGE_BOUND.value: "Range-bound conditions - avoid directional trades"
        }.get(self.signal, "No clear signal")

        return action


# ===================== Config =====================


@dataclass
class OFConfig:
    """
    Order Flow Analysis Configuration.

    Supports phase-specific tuning via factory methods:
        OFConfig.for_ib()       - IB formation (0-30 min), 1-min candles
        OFConfig.for_post_ib()  - Post-IB (30-60 min), 1-min candles
        OFConfig.for_5min()     - Mid-session (60-120 min), 5-min candles
        OFConfig.for_15min()    - Mature session (120+ min), 15-min candles
    """
    # --- Timeframe identification ---
    timeframe: int = 5  # Candle timeframe in minutes (1, 5, 15)

    # --- Volume thresholds ---
    vol_lookback: int = 8
    vol_z_spike: float = 1.0  # z-score threshold for "volume spike"
    vol_z_high: float = 0.8  # z-score threshold for "high volume"

    # --- Body/wick thresholds ---
    small_body_frac_of_range: float = 0.3  # small progress threshold for absorption
    wick_ratio_threshold: float = 0.5  # "dominant wick" threshold
    inside_breakout_min_body: float = 0.4  # min body fraction for breakout bar
    pullback_frac_max: float = 0.5  # momentum flag: bar2 body < this * bar1 body
    breakout_confirm: bool = True  # require third bar confirm for inside-bar breakout

    # --- Divergence ---
    divergence_lookback: int = 6
    divergence_min_slope_gap: float = 1e-6

    # --- Buying pressure ---
    buying_pressure_bull: float = 0.6
    buying_pressure_bear: float = 0.4
    use_cumulative_since_start: bool = True  # kept for compatibility

    # --- Session awareness ---
    exchange_tz: str = "America/Los_Angeles"
    rth_start: str = "06:30"  # HH:MM 24h
    rth_end: str = "13:00"

    # --- Lookbacks ---
    confidence_lookback: int = 6
    momentum_recent: int = 3
    momentum_earlier: int = 3
    volume_profile_lookback: int = 8
    delta_trend_lookback: int = 6

    # --- ATR ---
    atr_period: int = 14  # ATR calculation period

    # --- Pattern scoring ---
    pattern_weight: float = 0.15  # Weight of pattern component in scoring (0-1)

    # --- Momentum thresholds ---
    momentum_threshold: float = 0.4  # Threshold for momentum detection
    strong_momentum_threshold: float = 0.7  # Strong momentum threshold

    # --- Delta thresholds ---
    delta_threshold: float = 0.3  # Delta significance threshold

    # --- Two-bar flag tuning ---
    flag_min_body_frac: float = 0.55  # A and C must have strong bodies
    flag_breakout_min_body: float = 0.45  # C must be solid body
    flag_pullback_max_retrace: float = 0.45  # B's low should not retrace >45% of A's body
    flag_pullback_max_body: float = 0.6  # B body <= 60% of A body
    flag_pullback_slope_max: float = 0.35  # max downward slope of B vs A's height (shallow)
    flag_vol_spike_z: float = 1.0  # A volume spike threshold
    flag_vol_dryup_z: float = -0.2  # B relative volume dry-up (z vs session mean)
    flag_breakout_reexpansion_z: float = 0.5  # C volume re-expansion threshold
    flag_breakout_close_pct: float = 0.2  # C must close in top 20% of its range (or bottom for bears)

    # --- Phase-specific flags (informational) ---
    phase_name: str = "default"  # "ib", "post_ib", "mid_session", "mature"
    ib_formation: bool = False  # Are we forming IB?
    ib_breakout_watch: bool = False  # Watch for IB breakout?
    noise_filter_mode: bool = False  # Heavy noise filtering?

    @classmethod
    def for_ib(cls) -> "OFConfig":
        """
        IB Formation phase (0-30 min) - 1-min candles.
        High resolution, sensitive to flow changes during Initial Balance formation.
        """
        return cls(
            timeframe=1,
            phase_name="ib",
            ib_formation=True,
            ib_breakout_watch=False,
            noise_filter_mode=False,

            # Lookbacks for 1-min (in bars)
            vol_lookback=15,  # 15 min
            divergence_lookback=10,  # 10 min
            momentum_recent=5,  # 5 min
            momentum_earlier=5,  # 5 min
            delta_trend_lookback=10,  # 10 min
            volume_profile_lookback=20,  # 20 min
            confidence_lookback=12,  # 12 min

            # Higher vol thresholds - 1-min has more noise
            vol_z_spike=1.5,
            vol_z_high=1.2,
            flag_vol_spike_z=1.5,
            flag_vol_dryup_z=-0.1,
            flag_breakout_reexpansion_z=0.6,

            # Tighter body thresholds for 1-min bars
            small_body_frac_of_range=0.4,
            wick_ratio_threshold=0.6,
            inside_breakout_min_body=0.45,

            # ATR
            atr_period=10,

            # Lower pattern weight - patterns less reliable on 1-min
            pattern_weight=0.10,

            # Momentum - more sensitive early
            momentum_threshold=0.5,
            strong_momentum_threshold=0.8,

            # Delta
            delta_threshold=0.25,

            # Standard settings
            pullback_frac_max=0.5,
            breakout_confirm=True,
            divergence_min_slope_gap=1e-6,
            buying_pressure_bull=0.6,
            buying_pressure_bear=0.4,
            use_cumulative_since_start=True,
            exchange_tz="America/Los_Angeles",
            rth_start="06:30",
            rth_end="13:00",
            flag_min_body_frac=0.55,
            flag_breakout_min_body=0.45,
            flag_pullback_max_retrace=0.45,
            flag_pullback_max_body=0.6,
            flag_pullback_slope_max=0.35,
            flag_breakout_close_pct=0.2,
        )

    @classmethod
    def for_post_ib(cls) -> "OFConfig":
        """
        Post-IB phase (30-60 min) - 1-min candles.
        IB breakout detection, slightly more relaxed than IB formation.
        """
        return cls(
            timeframe=1,
            phase_name="post_ib",
            ib_formation=False,
            ib_breakout_watch=True,
            noise_filter_mode=False,

            # Lookbacks for 1-min (in bars) - slightly longer than IB
            vol_lookback=20,  # 20 min
            divergence_lookback=12,  # 12 min
            momentum_recent=6,  # 6 min
            momentum_earlier=6,  # 6 min
            delta_trend_lookback=12,  # 12 min
            volume_profile_lookback=30,  # 30 min
            confidence_lookback=15,  # 15 min

            # Lower vol thresholds - breakouts need volume confirmation
            vol_z_spike=1.2,
            vol_z_high=1.0,
            flag_vol_spike_z=1.2,
            flag_vol_dryup_z=-0.15,
            flag_breakout_reexpansion_z=0.5,

            # Body thresholds
            small_body_frac_of_range=0.35,
            wick_ratio_threshold=0.55,
            inside_breakout_min_body=0.42,

            # ATR
            atr_period=15,

            # Pattern weight
            pattern_weight=0.12,

            # Momentum
            momentum_threshold=0.45,
            strong_momentum_threshold=0.75,

            # Delta
            delta_threshold=0.25,

            # Standard settings
            pullback_frac_max=0.5,
            breakout_confirm=True,
            divergence_min_slope_gap=1e-6,
            buying_pressure_bull=0.6,
            buying_pressure_bear=0.4,
            use_cumulative_since_start=True,
            exchange_tz="America/Los_Angeles",
            rth_start="06:30",
            rth_end="13:00",
            flag_min_body_frac=0.55,
            flag_breakout_min_body=0.45,
            flag_pullback_max_retrace=0.45,
            flag_pullback_max_body=0.6,
            flag_pullback_slope_max=0.35,
            flag_breakout_close_pct=0.2,
        )

    @classmethod
    def for_5min(cls) -> "OFConfig":
        """
        Mid-session phase (60-120 min) - 5-min candles.
        Standard analysis, balanced settings.
        """
        return cls(
            timeframe=5,
            phase_name="mid_session",
            ib_formation=False,
            ib_breakout_watch=False,
            noise_filter_mode=False,

            # Lookbacks for 5-min (in bars)
            vol_lookback=12,  # 1 hour
            divergence_lookback=8,  # 40 min
            momentum_recent=4,  # 20 min
            momentum_earlier=4,  # 20 min
            delta_trend_lookback=6,  # 30 min
            volume_profile_lookback=12,  # 1 hour
            confidence_lookback=8,  # 40 min

            # Standard vol thresholds
            vol_z_spike=1.0,
            vol_z_high=0.8,
            flag_vol_spike_z=1.0,
            flag_vol_dryup_z=-0.15,
            flag_breakout_reexpansion_z=0.5,

            # Standard body thresholds
            small_body_frac_of_range=0.3,
            wick_ratio_threshold=0.5,
            inside_breakout_min_body=0.4,

            # ATR
            atr_period=14,

            # Pattern weight
            pattern_weight=0.15,

            # Momentum
            momentum_threshold=0.4,
            strong_momentum_threshold=0.7,

            # Delta
            delta_threshold=0.3,

            # Standard settings
            pullback_frac_max=0.5,
            breakout_confirm=True,
            divergence_min_slope_gap=1e-6,
            buying_pressure_bull=0.6,
            buying_pressure_bear=0.4,
            use_cumulative_since_start=True,
            exchange_tz="America/Los_Angeles",
            rth_start="06:30",
            rth_end="13:00",
            flag_min_body_frac=0.55,
            flag_breakout_min_body=0.45,
            flag_pullback_max_retrace=0.45,
            flag_pullback_max_body=0.6,
            flag_pullback_slope_max=0.35,
            flag_breakout_close_pct=0.2,
        )

    @classmethod
    def for_15min(cls) -> "OFConfig":
        """
        Mature session phase (120+ min) - 15-min candles.
        Noise filtering, trend confirmation focus.
        """
        return cls(
            timeframe=15,
            phase_name="mature",
            ib_formation=False,
            ib_breakout_watch=False,
            noise_filter_mode=True,

            # Lookbacks for 15-min (in bars)
            vol_lookback=8,  # 2 hours
            divergence_lookback=5,  # 75 min
            momentum_recent=3,  # 45 min
            momentum_earlier=3,  # 45 min
            delta_trend_lookback=4,  # 1 hour
            volume_profile_lookback=8,  # 2 hours
            confidence_lookback=6,  # 90 min

            # Standard vol thresholds - 15-min bars are smoother
            vol_z_spike=1.0,
            vol_z_high=0.8,
            flag_vol_spike_z=1.0,
            flag_vol_dryup_z=-0.2,
            flag_breakout_reexpansion_z=0.5,

            # Standard body thresholds
            small_body_frac_of_range=0.3,
            wick_ratio_threshold=0.5,
            inside_breakout_min_body=0.4,

            # ATR
            atr_period=10,

            # Pattern weight
            pattern_weight=0.15,

            # Momentum - slightly higher thresholds for confirmation
            momentum_threshold=0.45,
            strong_momentum_threshold=0.7,

            # Delta
            delta_threshold=0.35,

            # Standard settings
            pullback_frac_max=0.5,
            breakout_confirm=True,
            divergence_min_slope_gap=1e-6,
            buying_pressure_bull=0.6,
            buying_pressure_bear=0.4,
            use_cumulative_since_start=True,
            exchange_tz="America/Los_Angeles",
            rth_start="06:30",
            rth_end="13:00",
            flag_min_body_frac=0.55,
            flag_breakout_min_body=0.45,
            flag_pullback_max_retrace=0.45,
            flag_pullback_max_body=0.6,
            flag_pullback_slope_max=0.35,
            flag_breakout_close_pct=0.2,
        )

    @classmethod
    def for_phase(cls, phase: str) -> "OFConfig":
        """
        Factory method to get config by phase name.

        Args:
            phase: One of "ib", "post_ib", "mid_session", "mature"

        Returns:
            OFConfig tuned for that phase
        """
        factories = {
            "ib": cls.for_ib,
            "post_ib": cls.for_post_ib,
            "mid_session": cls.for_5min,
            "mature": cls.for_5min, # cls.for_15min,
        }
        factory = factories.get(phase, cls.for_5min)
        return factory()


@dataclass
class CandlestickContext:
    """Candlestick pattern context for order flow"""
    pattern_type: PatternType
    pattern_strength: CandlePattern
    pattern_name: str
    at_key_level: bool
    with_volume: bool
    volume_ratio: float
    pattern_description: str
    confidence_score: float


class TradeAction(Enum):
    """Clear action recommendations"""
    STRONG_LONG = "strong_long"
    LONG = "long"
    WEAK_LONG = "weak_long"
    STRONG_SHORT = "strong_short"
    SHORT = "short"
    WEAK_SHORT = "weak_short"
    NO_TRADE = "no_trade"
    FADE_LONG = "fade_long"  # Counter-trend in exhaustion
    FADE_SHORT = "fade_short"  # Counter-trend in exhaustion


@dataclass
class MMRResult:
    """MMR classification with confidence for position sizing"""
    regime: MMR
    confidence: float  # 0-100
    daily_aligned: bool  # Intraday matches daily
    size_multiplier: float  # 0.25 to 1.0


@dataclass
class OFSDecision:
    """Complete trade decision with reasoning"""
    allow_trade: bool
    action: TradeAction
    direction: str  # "long", "short", "none"
    conviction: str  # "high", "medium", "low", "none"
    position_size: str  # "full", "half", "quarter", "none"

    # Scores
    net_score: float
    confidence: float
    signal_strength: SignalStrength

    # Regime context
    effective_mmr: str
    intraday_mmr: str
    flow_direction: str
    flow_energy: float
    exhaustion_score: float

    # Reasoning
    reasons_for: List[str] = field(default_factory=list)
    reasons_against: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    # Detailed notes from trade scoring (FLOW, EXH, MMR, PAT, WEIGHTS, SCORES trail)
    notes: List[str] = field(default_factory=list)

    def write_to(self, notes: List[str]) -> None:
        """
        Append key trade decision fields as formatted strings to the provided notes list.
        """
        notes.append(f"[OFS] ALLOW TRADE: {self.allow_trade}")
        notes.append(f"[OFS] action: {self.action.value}")
        notes.append(f"[OFS] DIRECTION: {self.direction}")
        notes.append(f"[OFS] conviction: {self.conviction}")
        notes.append(f"[OFS] position_size: {self.position_size}")
        notes.append(f"[OFS] net_score: {round(self.net_score, 2)}")
        notes.append(f"[OFS] confidence: {round(self.confidence, 2)}")
        notes.append(f"[OFS] signal_strength: {self.signal_strength.name}")
        notes.append(f"[OFS] effective_mmr: {self.effective_mmr}")
        notes.append(f"[OFS] intraday_mmr: {self.intraday_mmr}")
        notes.append(f"[OFS] flow_direction: {self.flow_direction}")
        notes.append(f"[OFS] flow_energy: {round(self.flow_energy, 2)}")
        notes.append(f"[OFS] exhaustion_score: {round(self.exhaustion_score, 2)}")
        notes.append(f"[OFS] reasons_for: {self.reasons_for}")
        notes.append(f"[OFS] reasons_against: {self.reasons_against}")
        notes.append(f"[OFS] warnings: {self.warnings}")

    def to_dict(self) -> dict:
        """Serialize to dictionary for JSON/logging"""
        return {
            "allow_trade": self.allow_trade,
            "action": self.action.value,
            "direction": self.direction,
            "conviction": self.conviction,
            "position_size": self.position_size,
            "net_score": round(self.net_score, 2),
            "confidence": round(self.confidence, 2),
            "signal_strength": self.signal_strength.name,
            "effective_mmr": self.effective_mmr,
            "intraday_mmr": self.intraday_mmr,
            "flow_direction": self.flow_direction,
            "flow_energy": round(self.flow_energy, 2),
            "exhaustion_score": round(self.exhaustion_score, 2),
            "reasons_for": self.reasons_for,
            "reasons_against": self.reasons_against,
            "warnings": self.warnings,
            "notes": self.notes
        }

    def summary(self) -> str:
        """One-line summary for logging"""
        status = "DO TRADE" if self.allow_trade else "NO TRADE"
        return (
            f"{status} | {self.action.value} | conviction={self.conviction} | "
            f"size={self.position_size} | net={self.net_score:.1f} | "
            f"conf={self.confidence:.1f} | mmr={self.effective_mmr}"
        )

    def detailed_report(self) -> str:
        """Full reasoning report"""
        lines = [
            "",
            f"OFA TRADE DECISION: {'ALLOWED' if self.allow_trade else 'BLOCKED'}",

            f"Action:          {self.action.value}",
            f"Direction:       {self.direction}",
            f"Conviction:      {self.conviction}",
            f"Position Size:   {self.position_size}",
            "",
            "--- Scores ---",
            f"Net Score:       {self.net_score:.1f}",
            f"Confidence:      {self.confidence:.1f}",
            f"Signal Strength:   {self.signal_strength.name}",
            "",
            "--- Regime ---",
            f"MMR:             {self.effective_mmr}",
            f"Flow Direction:  {self.flow_direction}",
            f"Flow Energy:     {self.flow_energy:.1f}",
            f"Exhaustion:      {self.exhaustion_score:.1f}",
        ]

        if self.notes:
            lines.append("")
            lines.append("--- Scoring Trail ---")
            for n in self.notes:
                lines.append(f"   {n}")

        if self.reasons_for:
            lines.append("")
            lines.append("✅ Reasons FOR trade:")
            for r in self.reasons_for:
                lines.append(f"   • {r}")

        if self.reasons_against:
            lines.append("")
            lines.append("❌ Reasons AGAINST trade:")
            for r in self.reasons_against:
                lines.append(f"   • {r}")

        if self.warnings:
            lines.append("")
            lines.append("⚠️  Warnings:")
            for w in self.warnings:
                lines.append(f"   • {w}")

        lines.append("=" * 60)
        return "\n".join(lines)


@dataclass
class TradeabilityConfig:
    """Configurable thresholds for trade decisions"""
    # Minimum scores
    min_net_score: float = 10.0  # Minimum directional bias
    min_confidence: float = 55.0  # Minimum confidence
    min_signal_strength: SignalStrength = SignalStrength.MODERATE  # Minimum entry quality (FAIR+)

    # Flow thresholds
    min_flow_energy: float = 35.0  # Below this = no trade
    max_exhaustion_for_continuation: float = 60.0  # Above = fade only

    # Conviction thresholds
    high_conviction_net: float = 35.0
    high_conviction_confidence: float = 75.0
    medium_conviction_net: float = 20.0
    medium_conviction_confidence: float = 60.0

    # Position sizing thresholds
    full_size_signal_strength: SignalStrength = SignalStrength.STRONG
    half_size_signal_strength: SignalStrength = SignalStrength.MODERATE

    # Regime-specific
    allow_defensive_trades: bool = True  # Trade in DEFENSIVE_CHOP_RISK?
    allow_exhaustion_continuation: bool = False  # Continue into exhaustion?
    allow_fade_trades: bool = True  # Counter-trend in exhaustion?
    fade_min_exhaustion: float = 65.0  # Min exhaustion for fade

    @classmethod
    def for_15min(cls) -> "TradeabilityConfig":
        return cls(
            min_net_score=15,
            min_confidence=65.0,
            min_signal_strength=SignalStrength.STRONG,
            min_flow_energy=40.0,
            max_exhaustion_for_continuation=60,
            high_conviction_net=40.0,
            high_conviction_confidence=80.0,
            medium_conviction_net=25.0,
            medium_conviction_confidence=65.0,
            full_size_signal_strength=SignalStrength.STRONG,
            half_size_signal_strength=SignalStrength.MODERATE,
            allow_defensive_trades=True,
            allow_exhaustion_continuation=False,
            allow_fade_trades=True,
            fade_min_exhaustion=70.0,
        )

    @classmethod
    def for_etfs(cls) -> "TradeabilityConfig":
        return cls(
            min_net_score=4,
            min_confidence=52.0,
            min_signal_strength=SignalStrength.STRONG,
            min_flow_energy=25.0,
            max_exhaustion_for_continuation=40,
            high_conviction_net=40.0,
            high_conviction_confidence=80.0,
            medium_conviction_net=25.0,
            medium_conviction_confidence=65.0,
            full_size_signal_strength=SignalStrength.STRONG,
            half_size_signal_strength=SignalStrength.MODERATE,
            allow_defensive_trades=True,
            allow_exhaustion_continuation=False,
            allow_fade_trades=True,
            fade_min_exhaustion=50.0,
        )


@dataclass
class OFSScore(OFSBaseScore):
    """Extended TradeScore with candlestick context"""
    candlestick_context: CandlestickContext = None
    pattern_confluence: bool = False
    stop: Optional[float] = None
    target: Optional[float] = None
    notes: Optional[List[str]] = None

    def to_dict(self) -> Dict:
        base_dict = super().to_dict()
        if self.candlestick_context:
            base_dict.update({
                'candlestick_pattern': self.candlestick_context.pattern_name,
                'pattern_strength': self.candlestick_context.pattern_strength.name,
                'pattern_confluence': self.pattern_confluence,
                'pattern_confidence': round(self.candlestick_context.confidence_score, 1),
                'pattern_with_volume': bool(self.candlestick_context.with_volume),
                'pattern_at_key_level': bool(self.candlestick_context.at_key_level),
            })

        return base_dict

    def write_to(self, integ_notes: List[str]) -> None:
        """
        Append key trade score fields and OFSScore-specific fields to the provided notes list.
        """
        super().write_to(integ_notes)
        if self.candlestick_context:
            integ_notes.append(f"[OFS] candlestick_pattern: {self.candlestick_context.pattern_name}")
            integ_notes.append(f"[OFS] pattern_strength: {self.candlestick_context.pattern_strength.name}")
            integ_notes.append(f"[OFS] pattern_confluence: {self.pattern_confluence}")
            integ_notes.append(f"[OFS] pattern_confidence: {self.candlestick_context.confidence_score:.1f}")
            integ_notes.append(f"[OFS] pattern_with_volume: {self.candlestick_context.with_volume}")
            integ_notes.append(f"[OFS] pattern_at_key_level: {self.candlestick_context.at_key_level}")
        if self.stop is not None:
            integ_notes.append(f"[OFS] stop: {self.stop}")

@dataclass
class OrderFlowAnalysisResult(BaseFlowAnalysisResult):
    """Extended analysis result with candlestick information"""
    candlestick_pattern: str = "none"
    candlestick_strength: str = "neutral"
    pattern_confidence: float = 0.0
    pattern_order_flow_alignment: bool = False

    def to_dict(self) -> Dict[str, str]:
        d = super().to_dict()
        d['candlestick_pattern'] = self.candlestick_pattern
        d['candlestick_strength'] = self.candlestick_strength
        d['pattern_confidence'] = f"{self.pattern_confidence:.1f}"
        d['pattern_order_flow_alignment'] = str(self.pattern_order_flow_alignment)
        return d