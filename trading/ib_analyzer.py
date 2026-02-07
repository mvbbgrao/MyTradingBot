"""
IB (Initial Balance) Analyzer Module

Multi-timeframe analysis of Initial Balance period to classify
session bias and provide soft gating for trade decisions.

Key Principle:
- IB is STATIC (set once at session start)
- IB provides CONTEXT not hard blocks
- CD and Price vs Open can override IB bias

CHANGES:
========
1. Added rvol_cum_20 tracking for IB volume strength
2. Added IBVolumeSupport enum for volume classification
3. Added volume fields to IBAnalysis
4. Added volume as Factor 7 in _classify()
5. Updated get_trade_impact to consider volume
6. IB without volume = weaker confidence

Usage:
    from ib_analyzer import IBAnalyzer, IBAnalysis

    analyzer = IBAnalyzer()
    ib = analyzer.analyze(candle_15m, candles_5m, candles_1m)

    # Use in trade gating
    mult, reason = analyzer.get_trade_impact(ib, "long", current_price, session_open)
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Dict, Any
from enum import Enum


# =============================================================================
# ENUMS
# =============================================================================

class IBBias(Enum):
    STRONG_BULLISH = "strong_bullish"
    BULLISH = "bullish"
    WEAK_BULLISH = "weak_bullish"
    NEUTRAL = "neutral"
    WEAK_BEARISH = "weak_bearish"
    BEARISH = "bearish"
    STRONG_BEARISH = "strong_bearish"


class IBProgression(Enum):
    CONSISTENT_UP = "consistent_up"
    ACCELERATING_UP = "accelerating_up"
    DECELERATING_UP = "decelerating_up"
    CONSISTENT_DOWN = "consistent_down"
    ACCELERATING_DOWN = "accelerating_down"
    DECELERATING_DOWN = "decelerating_down"
    REVERSAL_UP = "reversal_up"  # Started down, ended up
    REVERSAL_DOWN = "reversal_down"  # Started up, ended down
    MIXED = "mixed"


class CDProgression(Enum):
    CONSISTENT_BUYING = "consistent_buying"
    CONSISTENT_SELLING = "consistent_selling"
    ACCELERATING = "accelerating"
    EXHAUSTING = "exhausting"
    REVERSING = "reversing"
    CHOPPY = "choppy"


class IBVolumeSupport(Enum):
    """IB volume participation classification based on rvol_cum_20."""
    SURGING = "surging"        # rvol_cum >= 2.0 - Exceptional participation
    STRONG = "strong"          # rvol_cum >= 1.5 - Strong participation
    MODERATE = "moderate"      # rvol_cum >= 1.2 - Above average
    NORMAL = "normal"          # rvol_cum >= 1.0 - Average
    WEAK = "weak"              # rvol_cum >= 0.8 - Below average
    VERY_WEAK = "very_weak"    # rvol_cum < 0.8 - Low participation


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class IBAnalysis:
    """
    Complete IB analysis from multi-timeframe data.
    """
    # Overall Classification
    bias: IBBias = IBBias.NEUTRAL
    strength: str = "weak"  # "strong" | "moderate" | "weak"
    confidence: float = 50.0  # 0-100

    # Price Metrics (from 15-min)
    ib_open: float = 0.0
    ib_close: float = 0.0
    ib_high: float = 0.0
    ib_low: float = 0.0
    ib_range: float = 0.0
    ib_change_pct: float = 0.0  # (close - open) / open * 100
    close_position: float = 0.5  # 0 = at low, 1 = at high

    # 5-min Phase Analysis
    initial_direction: str = "flat"  # First 5 min: "up" | "down" | "flat"
    mid_direction: str = "flat"  # Middle 5 min
    final_direction: str = "flat"  # Last 5 min
    progression: IBProgression = IBProgression.MIXED

    # 1-min Detail Analysis
    first_bar_direction: str = "flat"
    last_bar_direction: str = "flat"
    failed_reversal_in_ib: bool = False
    swing_high_bar: int = 0  # Which 1-min bar made high
    swing_low_bar: int = 0  # Which 1-min bar made low

    # CD Analysis
    cd_total: float = 0.0  # Total CD during IB
    cd_first_5min: float = 0.0
    cd_mid_5min: float = 0.0
    cd_last_5min: float = 0.0
    cd_progression: CDProgression = CDProgression.CHOPPY
    cd_direction_changes: int = 0  # How choppy was CD

    # =========================================================================
    # NEW: Volume Analysis (rvol_cum_20)
    # =========================================================================
    ib_rvol_cum: float = 1.0                          # rvol_cum_20 at IB close
    ib_volume_support: IBVolumeSupport = IBVolumeSupport.NORMAL
    ib_has_volume: bool = True                        # rvol_cum >= 1.0
    ib_volume_surging: bool = False                   # rvol_cum >= 2.0
    ib_volume_weak: bool = False                      # rvol_cum < 1.0

    # Scoring Components
    bearish_signals: int = 0
    bullish_signals: int = 0
    volume_signals: int = 0  # NEW: Volume contribution to score

    def __post_init__(self):
        """Calculate derived fields."""
        if self.ib_high > 0 and self.ib_low > 0:
            self.ib_range = self.ib_high - self.ib_low

    @property
    def is_bearish(self) -> bool:
        return self.bias in [IBBias.BEARISH, IBBias.STRONG_BEARISH, IBBias.WEAK_BEARISH]

    @property
    def is_strong_bearish(self) -> bool:
        return self.bias in [IBBias.BEARISH, IBBias.STRONG_BEARISH]

    @property
    def is_bullish(self) -> bool:
        return self.bias in [IBBias.BULLISH, IBBias.STRONG_BULLISH, IBBias.WEAK_BULLISH]

    @property
    def is_strong(self) -> bool:
        return self.strength == "strong"

    @property
    def ib_mid(self) -> float:
        return (self.ib_high + self.ib_low) / 2 if self.ib_high > 0 else 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for logging."""
        return {
            "bias": self.bias.value,
            "strength": self.strength,
            "confidence": round(self.confidence, 1),
            "ib_open": round(self.ib_open, 2),
            "ib_close": round(self.ib_close, 2),
            "ib_high": round(self.ib_high, 2),
            "ib_low": round(self.ib_low, 2),
            "ib_mid": round(self.ib_mid, 2),
            "ib_range": round(self.ib_range, 2),
            "ib_change_pct": round(self.ib_change_pct, 3),
            "close_position": round(self.close_position, 2),
            "progression": self.progression.value,
            "cd_progression": self.cd_progression.value,
            "cd_total": round(self.cd_total, 0),
            "failed_reversal": self.failed_reversal_in_ib,
            "bearish_signals": self.bearish_signals,
            "bullish_signals": self.bullish_signals,
            # NEW: Volume fields
            "ib_rvol_cum": round(self.ib_rvol_cum, 2),
            "ib_volume_support": self.ib_volume_support.value,
            "ib_has_volume": self.ib_has_volume,
            "volume_signals": self.volume_signals,
        }

    def write_to(self, notes: List[str], prefix: str = "") -> None:
        """Write analysis to log notes."""
        p = prefix
        notes.append(f"{p}[IB_ANALYSIS] bias={self.bias.value} strength={self.strength} conf={self.confidence:.0f}%")
        notes.append(
            f"{p}[IB_PRICE] open={self.ib_open:.2f} close={self.ib_close:.2f} high={self.ib_high:.2f} low={self.ib_low:.2f}")
        notes.append(f"{p}[IB_PRICE] change={self.ib_change_pct:.2f}% close_pos={self.close_position:.2f}")
        notes.append(
            f"{p}[IB_PROGRESSION] {self.initial_direction} → {self.mid_direction} → {self.final_direction} = {self.progression.value}")
        notes.append(f"{p}[IB_CD] total={self.cd_total:.0f} progression={self.cd_progression.value}")
        # NEW: Volume logging
        notes.append(f"{p}[IB_VOLUME] rvol_cum={self.ib_rvol_cum:.2f} support={self.ib_volume_support.value} has_volume={self.ib_has_volume}")
        if self.failed_reversal_in_ib:
            notes.append(f"{p}[IB_DETAIL] Failed reversal detected within IB")
        notes.append(f"{p}[IB_SIGNALS] bearish={self.bearish_signals} bullish={self.bullish_signals} volume={self.volume_signals}")


@dataclass
class IBTradeImpact:
    """
    Impact of IB analysis on trade decision.
    """
    allows_trade: bool = True
    quality_multiplier: float = 1.0
    reason: str = ""
    ib_bias: IBBias = IBBias.NEUTRAL
    ib_strength: str = "weak"
    is_counter_ib: bool = False  # Trading against IB bias
    structure_flipped: bool = False  # Red to green or green to red

    # NEW: Volume impact
    ib_has_volume: bool = True
    volume_penalty_applied: bool = False


# =============================================================================
# IB ANALYZER
# =============================================================================

class IBAnalyzer:
    """
    Multi-timeframe IB analyzer.

    Analyzes first 15 minutes using:
    - 15-min bar: Overall IB summary
    - 5-min bars (3): Phase progression
    - 1-min bars (15): Detailed action
    """

    # Volume thresholds
    RVOL_SURGING = 2.0
    RVOL_STRONG = 1.5
    RVOL_MODERATE = 1.2
    RVOL_NORMAL = 1.0
    RVOL_WEAK = 0.8

    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize analyzer with optional config.

        Config options:
            strong_change_pct: Threshold for strong move (default 0.3%)
            moderate_change_pct: Threshold for moderate move (default 0.15%)
            strong_close_position: Threshold for strong close (default 0.25/0.75)
        """
        self.config = config or {}

        # Thresholds
        self.strong_change_pct = self.config.get("strong_change_pct", 0.3)
        self.moderate_change_pct = self.config.get("moderate_change_pct", 0.15)
        self.strong_close_low = self.config.get("strong_close_low", 0.25)
        self.strong_close_high = self.config.get("strong_close_high", 0.75)
        self.direction_threshold = self.config.get("direction_threshold", 0.08)

    def analyze(
            self,
            candle_15m,  # Single 15-min candle
            candles_5m: List = None,  # 3 x 5-min candles
            candles_1m: List = None  # 15 x 1-min candles
    ) -> IBAnalysis:
        """
        Analyze IB using available timeframes.

        Args:
            candle_15m: The 15-minute IB candle (required)
            candles_5m: Three 5-minute candles covering IB (optional)
            candles_1m: Fifteen 1-minute candles covering IB (optional)

        Returns:
            IBAnalysis with complete classification
        """
        result = IBAnalysis()

        # =================================================================
        # 15-MIN ANALYSIS (Required)
        # =================================================================
        self._analyze_15m(candle_15m, result)

        # =================================================================
        # 5-MIN ANALYSIS (Optional but valuable)
        # =================================================================
        if candles_5m and len(candles_5m) >= 3:
            self._analyze_5m(candles_5m, result)

        # =================================================================
        # 1-MIN ANALYSIS (Optional - adds detail)
        # =================================================================
        if candles_1m and len(candles_1m) >= 10:
            self._analyze_1m(candles_1m, result)

        # =================================================================
        # COMBINE AND CLASSIFY
        # =================================================================
        self._classify(result)

        return result

    def _analyze_15m(self, candle, result: IBAnalysis) -> None:
        """Analyze 15-min IB candle."""
        result.ib_open = float(candle.open)
        result.ib_close = float(candle.close)
        result.ib_high = float(candle.high)
        result.ib_low = float(candle.low)
        result.ib_range = result.ib_high - result.ib_low

        # Change percentage
        if result.ib_open > 0:
            result.ib_change_pct = (result.ib_close - result.ib_open) / result.ib_open * 100

        # Close position within range
        if result.ib_range > 0:
            result.close_position = (result.ib_close - result.ib_low) / result.ib_range
        else:
            result.close_position = 0.5

        # CD from 15-min if available
        if hasattr(candle, 'delta_proxy') and candle.delta_proxy is not None:
            result.cd_total = float(candle.delta_proxy)

        # =====================================================================
        # NEW: Extract rvol_cum_20 for volume analysis
        # =====================================================================
        rvol_cum = 1.0
        if hasattr(candle, 'rvol_cum_20') and candle.rvol_cum_20 is not None:
            rvol_cum = float(candle.rvol_cum_20)

        result.ib_rvol_cum = rvol_cum

        # Classify volume support
        if rvol_cum >= self.RVOL_SURGING:
            result.ib_volume_support = IBVolumeSupport.SURGING
            result.ib_volume_surging = True
        elif rvol_cum >= self.RVOL_STRONG:
            result.ib_volume_support = IBVolumeSupport.STRONG
        elif rvol_cum >= self.RVOL_MODERATE:
            result.ib_volume_support = IBVolumeSupport.MODERATE
        elif rvol_cum >= self.RVOL_NORMAL:
            result.ib_volume_support = IBVolumeSupport.NORMAL
        elif rvol_cum >= self.RVOL_WEAK:
            result.ib_volume_support = IBVolumeSupport.WEAK
            result.ib_volume_weak = True
        else:
            result.ib_volume_support = IBVolumeSupport.VERY_WEAK
            result.ib_volume_weak = True

        # Set convenience flags
        result.ib_has_volume = rvol_cum >= self.RVOL_NORMAL

    def _analyze_5m(self, candles: List, result: IBAnalysis) -> None:
        """Analyze 5-min phase progression."""

        def get_direction(c) -> str:
            if c.open <= 0:
                return "flat"
            change = (c.close - c.open) / c.open * 100
            if change > self.direction_threshold:
                return "up"
            elif change < -self.direction_threshold:
                return "down"
            return "flat"

        def get_cd(c) -> float:
            return float(c.delta_proxy) if hasattr(c, 'delta_proxy') and c.delta_proxy else 0.0

        # Phase directions
        result.initial_direction = get_direction(candles[0])
        result.mid_direction = get_direction(candles[1])
        result.final_direction = get_direction(candles[2])

        # Phase CD
        result.cd_first_5min = get_cd(candles[0])
        result.cd_mid_5min = get_cd(candles[1])
        result.cd_last_5min = get_cd(candles[2])
        result.cd_total = result.cd_first_5min + result.cd_mid_5min + result.cd_last_5min

        # Classify progression
        dirs = [result.initial_direction, result.mid_direction, result.final_direction]

        if dirs == ["down", "down", "down"]:
            result.progression = IBProgression.CONSISTENT_DOWN
        elif dirs == ["up", "up", "up"]:
            result.progression = IBProgression.CONSISTENT_UP
        elif dirs[0] == "down" and dirs[2] == "down":
            if abs(result.cd_last_5min) > abs(result.cd_first_5min) * 1.3:
                result.progression = IBProgression.ACCELERATING_DOWN
            elif abs(result.cd_last_5min) < abs(result.cd_first_5min) * 0.7:
                result.progression = IBProgression.DECELERATING_DOWN
            else:
                result.progression = IBProgression.CONSISTENT_DOWN
        elif dirs[0] == "up" and dirs[2] == "up":
            if abs(result.cd_last_5min) > abs(result.cd_first_5min) * 1.3:
                result.progression = IBProgression.ACCELERATING_UP
            elif abs(result.cd_last_5min) < abs(result.cd_first_5min) * 0.7:
                result.progression = IBProgression.DECELERATING_UP
            else:
                result.progression = IBProgression.CONSISTENT_UP
        elif dirs[0] == "down" and dirs[2] == "up":
            result.progression = IBProgression.REVERSAL_UP
        elif dirs[0] == "up" and dirs[2] == "down":
            result.progression = IBProgression.REVERSAL_DOWN
        else:
            result.progression = IBProgression.MIXED

        # =====================================================================
        # NEW: Get rvol_cum from last 5-min bar if we have it
        # This gives us a more accurate reading at IB close
        # =====================================================================
        if len(candles) >= 3:
            last_5m = candles[2]  # Last 5-min bar of IB
            if hasattr(last_5m, 'rvol_cum_20') and last_5m.rvol_cum_20 is not None:
                rvol_cum = float(last_5m.rvol_cum_20)
                result.ib_rvol_cum = rvol_cum

                # Re-classify volume support
                if rvol_cum >= self.RVOL_SURGING:
                    result.ib_volume_support = IBVolumeSupport.SURGING
                    result.ib_volume_surging = True
                    result.ib_volume_weak = False
                elif rvol_cum >= self.RVOL_STRONG:
                    result.ib_volume_support = IBVolumeSupport.STRONG
                    result.ib_volume_surging = False
                    result.ib_volume_weak = False
                elif rvol_cum >= self.RVOL_MODERATE:
                    result.ib_volume_support = IBVolumeSupport.MODERATE
                    result.ib_volume_surging = False
                    result.ib_volume_weak = False
                elif rvol_cum >= self.RVOL_NORMAL:
                    result.ib_volume_support = IBVolumeSupport.NORMAL
                    result.ib_volume_surging = False
                    result.ib_volume_weak = False
                elif rvol_cum >= self.RVOL_WEAK:
                    result.ib_volume_support = IBVolumeSupport.WEAK
                    result.ib_volume_surging = False
                    result.ib_volume_weak = True
                else:
                    result.ib_volume_support = IBVolumeSupport.VERY_WEAK
                    result.ib_volume_surging = False
                    result.ib_volume_weak = True

                result.ib_has_volume = rvol_cum >= self.RVOL_NORMAL

    def _analyze_1m(self, candles: List, result: IBAnalysis) -> None:
        """Analyze 1-min detail."""

        def get_direction(c) -> str:
            if c.open <= 0:
                return "flat"
            change = (c.close - c.open) / c.open * 100
            if change > 0.05:
                return "up"
            elif change < -0.05:
                return "down"
            return "flat"

        # First and last bar
        result.first_bar_direction = get_direction(candles[0])
        result.last_bar_direction = get_direction(candles[-1])

        # Find swing high/low bars
        result.swing_low_bar = min(range(len(candles)), key=lambda i: candles[i].low)
        result.swing_high_bar = max(range(len(candles)), key=lambda i: candles[i].high)

        # Detect failed reversal within IB
        # Net bearish but tried to rally
        if result.ib_close < result.ib_open:
            # Made high AFTER making low, but then sold off
            if result.swing_high_bar > result.swing_low_bar and result.swing_high_bar < len(candles) - 2:
                result.failed_reversal_in_ib = True
        # Net bullish but tried to break down
        elif result.ib_close > result.ib_open:
            if result.swing_low_bar > result.swing_high_bar and result.swing_low_bar < len(candles) - 2:
                result.failed_reversal_in_ib = True

        # CD direction changes (choppiness)
        cd_values = [
            float(c.delta_proxy) if hasattr(c, 'delta_proxy') and c.delta_proxy else 0.0
            for c in candles
        ]

        result.cd_direction_changes = sum(
            1 for i in range(1, len(cd_values))
            if cd_values[i] * cd_values[i - 1] < 0 and abs(cd_values[i]) > 100 and abs(cd_values[i - 1]) > 100
        )

        # Classify CD progression
        if result.cd_direction_changes <= 3:
            if result.cd_total < 0:
                result.cd_progression = CDProgression.CONSISTENT_SELLING
            elif result.cd_total > 0:
                result.cd_progression = CDProgression.CONSISTENT_BUYING
            else:
                result.cd_progression = CDProgression.CHOPPY
        elif abs(result.cd_last_5min) > abs(result.cd_first_5min) * 1.5:
            result.cd_progression = CDProgression.ACCELERATING
        elif abs(result.cd_last_5min) < abs(result.cd_first_5min) * 0.5:
            result.cd_progression = CDProgression.EXHAUSTING
        elif result.cd_first_5min * result.cd_last_5min < 0:
            result.cd_progression = CDProgression.REVERSING
        else:
            result.cd_progression = CDProgression.CHOPPY

        # =====================================================================
        # NEW: Get rvol_cum from last 1-min bar for most accurate reading
        # =====================================================================
        if candles:
            last_1m = candles[-1]
            if hasattr(last_1m, 'rvol_cum_20') and last_1m.rvol_cum_20 is not None:
                rvol_cum = float(last_1m.rvol_cum_20)
                result.ib_rvol_cum = rvol_cum

                # Re-classify volume support with most accurate reading
                if rvol_cum >= self.RVOL_SURGING:
                    result.ib_volume_support = IBVolumeSupport.SURGING
                    result.ib_volume_surging = True
                    result.ib_volume_weak = False
                elif rvol_cum >= self.RVOL_STRONG:
                    result.ib_volume_support = IBVolumeSupport.STRONG
                    result.ib_volume_surging = False
                    result.ib_volume_weak = False
                elif rvol_cum >= self.RVOL_MODERATE:
                    result.ib_volume_support = IBVolumeSupport.MODERATE
                    result.ib_volume_surging = False
                    result.ib_volume_weak = False
                elif rvol_cum >= self.RVOL_NORMAL:
                    result.ib_volume_support = IBVolumeSupport.NORMAL
                    result.ib_volume_surging = False
                    result.ib_volume_weak = False
                elif rvol_cum >= self.RVOL_WEAK:
                    result.ib_volume_support = IBVolumeSupport.WEAK
                    result.ib_volume_surging = False
                    result.ib_volume_weak = True
                else:
                    result.ib_volume_support = IBVolumeSupport.VERY_WEAK
                    result.ib_volume_surging = False
                    result.ib_volume_weak = True

                result.ib_has_volume = rvol_cum >= self.RVOL_NORMAL

    def _classify(self, result: IBAnalysis) -> None:
        """
        Combine all factors into final classification.
        """
        bearish = 0
        bullish = 0
        volume_contribution = 0  # NEW: Track volume contribution

        # -----------------------------------------------------------------
        # Factor 1: Price Change
        # -----------------------------------------------------------------
        if result.ib_change_pct <= -self.strong_change_pct:
            bearish += 2
        elif result.ib_change_pct <= -self.moderate_change_pct:
            bearish += 1
        elif result.ib_change_pct >= self.strong_change_pct:
            bullish += 2
        elif result.ib_change_pct >= self.moderate_change_pct:
            bullish += 1

        # -----------------------------------------------------------------
        # Factor 2: Close Position
        # -----------------------------------------------------------------
        if result.close_position < self.strong_close_low:
            bearish += 2
        elif result.close_position < 0.4:
            bearish += 1
        elif result.close_position > self.strong_close_high:
            bullish += 2
        elif result.close_position > 0.6:
            bullish += 1

        # -----------------------------------------------------------------
        # Factor 3: Progression
        # -----------------------------------------------------------------
        if result.progression in [IBProgression.CONSISTENT_DOWN, IBProgression.ACCELERATING_DOWN]:
            bearish += 2
        elif result.progression == IBProgression.DECELERATING_DOWN:
            bearish += 1
        elif result.progression == IBProgression.REVERSAL_DOWN:
            bearish += 1  # Started bullish, ended bearish (bulls trapped)
        elif result.progression in [IBProgression.CONSISTENT_UP, IBProgression.ACCELERATING_UP]:
            bullish += 2
        elif result.progression == IBProgression.DECELERATING_UP:
            bullish += 1
        elif result.progression == IBProgression.REVERSAL_UP:
            bullish += 1  # Started bearish, ended bullish

        # -----------------------------------------------------------------
        # Factor 4: CD
        # -----------------------------------------------------------------
        if result.cd_progression == CDProgression.CONSISTENT_SELLING:
            bearish += 2
        elif result.cd_total < 0:
            bearish += 1
        elif result.cd_progression == CDProgression.CONSISTENT_BUYING:
            bullish += 2
        elif result.cd_total > 0:
            bullish += 1

        # -----------------------------------------------------------------
        # Factor 5: Final Direction (how IB ended)
        # -----------------------------------------------------------------
        if result.final_direction == "down" and result.last_bar_direction == "down":
            bearish += 1
        elif result.final_direction == "up" and result.last_bar_direction == "up":
            bullish += 1

        # -----------------------------------------------------------------
        # Factor 6: Failed Reversal
        # -----------------------------------------------------------------
        if result.failed_reversal_in_ib:
            if result.ib_close < result.ib_open:
                bearish += 1  # Tried to rally, failed = more bearish
            else:
                bullish += 1  # Tried to break, failed = more bullish

        # -----------------------------------------------------------------
        # NEW: Factor 7: Volume Participation
        # -----------------------------------------------------------------
        # Volume AMPLIFIES the directional bias, doesn't create it
        # Strong volume + direction = stronger conviction
        # Weak volume = less conviction in any direction

        if result.ib_volume_surging:  # rvol_cum >= 2.0
            # Surging volume amplifies the direction
            if bearish > bullish:
                bearish += 2
                volume_contribution = 2
            elif bullish > bearish:
                bullish += 2
                volume_contribution = 2
        elif result.ib_volume_support == IBVolumeSupport.STRONG:  # rvol_cum >= 1.5
            if bearish > bullish:
                bearish += 1
                volume_contribution = 1
            elif bullish > bearish:
                bullish += 1
                volume_contribution = 1
        elif result.ib_volume_weak:  # rvol_cum < 1.0
            # Weak volume = less conviction, reduce the leading side
            if bearish > bullish and bearish >= 2:
                bearish -= 1
                volume_contribution = -1
            elif bullish > bearish and bullish >= 2:
                bullish -= 1
                volume_contribution = -1

        # Store signals
        result.bearish_signals = bearish
        result.bullish_signals = bullish
        result.volume_signals = volume_contribution

        # -----------------------------------------------------------------
        # Final Classification
        # -----------------------------------------------------------------
        total = bearish + bullish

        if bearish >= bullish + 4:
            result.bias = IBBias.STRONG_BEARISH
            result.strength = "strong"
        elif bearish >= bullish + 2:
            result.bias = IBBias.BEARISH
            result.strength = "moderate" if bearish >= 5 else "weak"
        elif bearish > bullish:
            result.bias = IBBias.WEAK_BEARISH
            result.strength = "weak"
        elif bullish >= bearish + 4:
            result.bias = IBBias.STRONG_BULLISH
            result.strength = "strong"
        elif bullish >= bearish + 2:
            result.bias = IBBias.BULLISH
            result.strength = "moderate" if bullish >= 5 else "weak"
        elif bullish > bearish:
            result.bias = IBBias.WEAK_BULLISH
            result.strength = "weak"
        else:
            result.bias = IBBias.NEUTRAL
            result.strength = "weak"

        # Confidence - penalize if no volume
        if total > 0:
            base_confidence = (max(bearish, bullish) / total) * 100

            # NEW: Volume affects confidence
            if result.ib_volume_weak:
                # Weak volume = less confidence in the bias
                result.confidence = base_confidence * 0.75
            elif result.ib_volume_surging:
                # Surging volume = higher confidence
                result.confidence = min(100, base_confidence * 1.15)
            else:
                result.confidence = base_confidence
        else:
            result.confidence = 50.0

    def get_trade_impact(
            self,
            ib: IBAnalysis,
            direction: str,
            current_price: float,
            session_open: float
    ) -> IBTradeImpact:
        """
        Get IB impact on trade decision.

        This is a SOFT gate - returns multiplier, not hard block.
        Hard blocking is done by CD gate.

        Args:
            ib: IBAnalysis from analyze()
            direction: "long" or "short"
            current_price: Current price
            session_open: Session open price

        Returns:
            IBTradeImpact with multiplier and reason
        """
        result = IBTradeImpact(
            ib_bias=ib.bias,
            ib_strength=ib.strength,
            ib_has_volume=ib.ib_has_volume
        )

        # Check for structure flip
        price_above_open = current_price > session_open

        if direction == "long":
            # -----------------------------------------------------------------
            # STRUCTURE FLIP: Red to Green
            # -----------------------------------------------------------------
            if price_above_open and ib.is_bearish:
                result.structure_flipped = True
                result.quality_multiplier = 0.95
                result.reason = "Red to green - bearish IB overridden"
                # Apply volume penalty if needed
                result = self._apply_volume_penalty(result, ib, "long")
                return result

            # -----------------------------------------------------------------
            # BEARISH IB - Penalty for longs
            # -----------------------------------------------------------------
            if ib.bias == IBBias.STRONG_BEARISH:
                result.is_counter_ib = True
                if ib.progression in [IBProgression.CONSISTENT_DOWN, IBProgression.ACCELERATING_DOWN]:
                    result.quality_multiplier = 0.6
                    result.reason = "Strong bearish IB (consistent/accelerating)"
                elif ib.progression == IBProgression.DECELERATING_DOWN:
                    result.quality_multiplier = 0.7
                    result.reason = "Strong bearish IB (decelerating)"
                else:
                    result.quality_multiplier = 0.65
                    result.reason = "Strong bearish IB"

            elif ib.bias == IBBias.BEARISH:
                result.is_counter_ib = True
                if ib.cd_progression == CDProgression.EXHAUSTING:
                    result.quality_multiplier = 0.85
                    result.reason = "Bearish IB but CD exhausting"
                elif ib.cd_progression == CDProgression.CONSISTENT_SELLING:
                    result.quality_multiplier = 0.75
                    result.reason = "Bearish IB (consistent selling)"
                else:
                    result.quality_multiplier = 0.8
                    result.reason = "Bearish IB"

            elif ib.bias == IBBias.WEAK_BEARISH:
                result.is_counter_ib = True
                result.quality_multiplier = 0.9
                result.reason = "Weak bearish IB"

            # -----------------------------------------------------------------
            # NEUTRAL IB
            # -----------------------------------------------------------------
            elif ib.bias == IBBias.NEUTRAL:
                result.quality_multiplier = 1.0
                result.reason = "Neutral IB"

            # -----------------------------------------------------------------
            # BULLISH IB - Bonus for longs
            # -----------------------------------------------------------------
            elif ib.bias == IBBias.STRONG_BULLISH:
                result.quality_multiplier = 1.15
                result.reason = "Strong bullish IB"

            elif ib.bias == IBBias.BULLISH:
                result.quality_multiplier = 1.08
                result.reason = "Bullish IB"

            elif ib.bias == IBBias.WEAK_BULLISH:
                result.quality_multiplier = 1.03
                result.reason = "Weak bullish IB"

        elif direction == "short":
            # -----------------------------------------------------------------
            # STRUCTURE FLIP: Green to Red
            # -----------------------------------------------------------------
            if not price_above_open and ib.is_bullish:
                result.structure_flipped = True
                result.quality_multiplier = 0.95
                result.reason = "Green to red - bullish IB overridden"
                # Apply volume penalty if needed
                result = self._apply_volume_penalty(result, ib, "short")
                return result

            # -----------------------------------------------------------------
            # BULLISH IB - Penalty for shorts
            # -----------------------------------------------------------------
            if ib.bias == IBBias.STRONG_BULLISH:
                result.is_counter_ib = True
                if ib.progression in [IBProgression.CONSISTENT_UP, IBProgression.ACCELERATING_UP]:
                    result.quality_multiplier = 0.6
                    result.reason = "Strong bullish IB (consistent/accelerating)"
                elif ib.progression == IBProgression.DECELERATING_UP:
                    result.quality_multiplier = 0.7
                    result.reason = "Strong bullish IB (decelerating)"
                else:
                    result.quality_multiplier = 0.65
                    result.reason = "Strong bullish IB"

            elif ib.bias == IBBias.BULLISH:
                result.is_counter_ib = True
                if ib.cd_progression == CDProgression.EXHAUSTING:
                    result.quality_multiplier = 0.85
                    result.reason = "Bullish IB but CD exhausting"
                elif ib.cd_progression == CDProgression.CONSISTENT_BUYING:
                    result.quality_multiplier = 0.75
                    result.reason = "Bullish IB (consistent buying)"
                else:
                    result.quality_multiplier = 0.8
                    result.reason = "Bullish IB"

            elif ib.bias == IBBias.WEAK_BULLISH:
                result.is_counter_ib = True
                result.quality_multiplier = 0.9
                result.reason = "Weak bullish IB"

            # -----------------------------------------------------------------
            # NEUTRAL IB
            # -----------------------------------------------------------------
            elif ib.bias == IBBias.NEUTRAL:
                result.quality_multiplier = 1.0
                result.reason = "Neutral IB"

            # -----------------------------------------------------------------
            # BEARISH IB - Bonus for shorts
            # -----------------------------------------------------------------
            elif ib.bias == IBBias.STRONG_BEARISH:
                result.quality_multiplier = 1.15
                result.reason = "Strong bearish IB"

            elif ib.bias == IBBias.BEARISH:
                result.quality_multiplier = 1.08
                result.reason = "Bearish IB"

            elif ib.bias == IBBias.WEAK_BEARISH:
                result.quality_multiplier = 1.03
                result.reason = "Weak bearish IB"

        # Apply volume adjustment
        result = self._apply_volume_penalty(result, ib, direction)

        return result

    def _apply_volume_penalty(
            self,
            result: IBTradeImpact,
            ib: IBAnalysis,
            direction: str
    ) -> IBTradeImpact:
        """
        Apply volume-based penalty/bonus to trade impact.

        NEW: IB without volume participation is less reliable.
        """
        if ib.ib_volume_weak:
            # Weak volume = IB less reliable, apply penalty
            result.quality_multiplier *= 0.85
            result.volume_penalty_applied = True
            result.reason = f"{result.reason} (weak IB volume: {ib.ib_rvol_cum:.2f})"

        elif ib.ib_volume_surging:
            # Surging volume = IB more reliable
            # Bonus if trading WITH IB bias, bigger penalty if against
            if result.is_counter_ib:
                # Trading against strong-volume IB = extra penalty
                result.quality_multiplier *= 0.90
                result.reason = f"{result.reason} (high IB volume supports bias: {ib.ib_rvol_cum:.2f})"
            else:
                # Trading with strong-volume IB = bonus
                result.quality_multiplier *= 1.08
                result.reason = f"{result.reason} (strong IB volume: {ib.ib_rvol_cum:.2f})"

        elif ib.ib_volume_support == IBVolumeSupport.STRONG:
            # Strong volume (but not surging)
            if not result.is_counter_ib:
                result.quality_multiplier *= 1.04
                result.reason = f"{result.reason} (good IB volume: {ib.ib_rvol_cum:.2f})"

        return result


# =============================================================================
# INTEGRATION HELPER
# =============================================================================

def analyze_ib_from_candles(
        candles_1m: List,
        candles_5m: List = None,
        config: Dict = None
) -> IBAnalysis:
    """
    Convenience function to analyze IB from 1-min candles.

    Automatically builds 5-min and 15-min aggregates if not provided.

    Args:
        candles_1m: First 15 one-minute candles of session
        candles_5m: Optional pre-built 5-min candles (3)
        config: Optional analyzer config

    Returns:
        IBAnalysis
    """
    if len(candles_1m) < 15:
        raise ValueError(f"Need 15 one-minute candles, got {len(candles_1m)}")

    # Take first 15 only
    candles_1m = candles_1m[:15]

    # Build 15-min candle
    candle_15m = _aggregate_candles(candles_1m)

    # Build 5-min candles if not provided
    if candles_5m is None or len(candles_5m) < 3:
        candles_5m = [
            _aggregate_candles(candles_1m[0:5]),
            _aggregate_candles(candles_1m[5:10]),
            _aggregate_candles(candles_1m[10:15])
        ]

    analyzer = IBAnalyzer(config)
    return analyzer.analyze(candle_15m, candles_5m, candles_1m)


def _aggregate_candles(candles: List):
    """
    Aggregate multiple candles into one.
    Returns a simple object with OHLC, delta_proxy, and rvol_cum_20.
    """
    if not candles:
        return None

    class AggregatedCandle:
        pass

    result = AggregatedCandle()
    result.open = candles[0].open
    result.close = candles[-1].close
    result.high = max(c.high for c in candles)
    result.low = min(c.low for c in candles)
    result.volume = sum(c.volume or 0 for c in candles)

    # Aggregate delta_proxy
    result.delta_proxy = sum(
        c.delta_proxy or 0 for c in candles
        if hasattr(c, 'delta_proxy')
    )

    # NEW: Take rvol_cum_20 from last candle (cumulative value)
    last_candle = candles[-1]
    if hasattr(last_candle, 'rvol_cum_20') and last_candle.rvol_cum_20 is not None:
        result.rvol_cum_20 = last_candle.rvol_cum_20
    else:
        result.rvol_cum_20 = 1.0

    return result