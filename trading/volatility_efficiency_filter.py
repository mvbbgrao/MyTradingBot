"""
Volatility and Efficiency Filters for Trading Strategy

This module provides filters to assess market conditions:
- ATR Ratio: Today's ATR vs historical average
- Range Expansion: Recent range vs prior range
- Efficiency Ratio (ER): Measure of price movement efficiency
- Late Trade Gate: Combined filter for trades after initial session

Usage:
    filter = VolatilityEfficiencyFilter()
    result = filter.evaluate(candles_15min, daily_stats_list)
    
    if result.allow_trade:
        # Proceed with trade logic
"""

import logging
from dataclasses import dataclass, field
from typing import List, Optional, Tuple
from datetime import date

from database.models import Candle, DailyStats


logger = logging.getLogger(__name__)


# =============================================================================
# CONFIGURATION
# =============================================================================

@dataclass
class VolatilityConfig:
    """Configuration for volatility and efficiency filters."""
    
    # ATR Ratio settings
    atr_sma_period: int = 10  # Days for ATR SMA
    atr_ratio_threshold: float = 1.10  # Minimum ATR ratio for expansion
    
    # IB Range Ratio settings
    ib_range_ratio_threshold: float = 1.10  # Minimum IB range ratio for expansion
    
    # Range expansion settings
    recent_bars: int = 4  # Bars for recent range calculation
    prior_bars: int = 6  # Bars for prior range calculation
    range_expansion_multiplier: float = 1.20  # Recent must be > prior * this
    
    # Efficiency Ratio settings
    er_period: int = 10  # Bars for ER calculation
    er_efficient_threshold: float = 0.55  # Above this = efficient trending
    er_chop_threshold: float = 0.35  # Below this = choppy
    
    # Late trade settings
    late_trade_bar_threshold: int = 8  # After this many 15-min bars, apply strict filter

    @classmethod
    def for_15min_6bars(cls) -> "VolatilityConfig":
        """
        Config for 15-min candles starting at 6 bars (1.5 hours).
        """
        return cls(
            late_trade_bar_threshold=8,  # 2 hours
            recent_bars=3,  # 45 min
            prior_bars=3,  # 45 min (total: 6 bars = 1.5 hours)
            er_period=5,  # needs 6 bars (5+1)
        )


# =============================================================================
# RESULT DATACLASSES
# =============================================================================

@dataclass
class ATRRatioResult:
    """Result of ATR ratio calculation."""
    atr_today: float
    atr_sma: float
    ratio: float
    is_elevated: bool
    
    def __str__(self) -> str:
        status = "ELEVATED" if self.is_elevated else "NORMAL"
        return f"ATR Ratio: {self.ratio:.2f} ({status}) - Today: {self.atr_today:.4f}, SMA: {self.atr_sma:.4f}"


@dataclass
class IBRangeRatioResult:
    """Result of IB range ratio check."""
    ib_range: float
    ib_range_avg: float
    ratio: float
    is_elevated: bool
    
    def __str__(self) -> str:
        status = "ELEVATED" if self.is_elevated else "NORMAL"
        return f"IB Range Ratio: {self.ratio:.2f} ({status}) - Today: {self.ib_range:.4f}, Avg: {self.ib_range_avg:.4f}"


@dataclass
class RangeExpansionResult:
    """Result of range expansion check."""
    recent_range: float
    prior_range: float
    ratio: float
    is_expanding: bool
    
    def __str__(self) -> str:
        status = "EXPANDING" if self.is_expanding else "CONTRACTING"
        return f"Range: {status} - Recent: {self.recent_range:.4f}, Prior: {self.prior_range:.4f}, Ratio: {self.ratio:.2f}"


@dataclass
class EfficiencyRatioResult:
    """Result of Efficiency Ratio calculation."""
    er_value: float
    net_movement: float
    total_movement: float
    classification: str  # "efficient", "neutral", "choppy"
    
    def __str__(self) -> str:
        return f"ER: {self.er_value:.3f} ({self.classification}) - Net: {self.net_movement:.4f}, Total: {self.total_movement:.4f}"


@dataclass
class VolatilityFilterResult:
    """Combined result of all volatility/efficiency checks."""
    atr_ratio: Optional[ATRRatioResult] = None
    ib_range_ratio: Optional[IBRangeRatioResult] = None
    range_expansion: Optional[RangeExpansionResult] = None
    efficiency_ratio: Optional[EfficiencyRatioResult] = None
    
    vol_expanding: bool = False
    is_late_session: bool = False
    allow_trade: bool = True
    reason: str = ""
    
    # Bar count info
    bars_elapsed: int = 0
    
    def __str__(self) -> str:
        lines = [
            f"=== Volatility Filter Result ===",
            f"Allow Trade: {self.allow_trade}",
            f"Reason: {self.reason}",
            f"Bars Elapsed: {self.bars_elapsed}",
            f"Late Session: {self.is_late_session}",
            f"Vol Expanding: {self.vol_expanding}",
        ]
        if self.atr_ratio:
            lines.append(str(self.atr_ratio))
        if self.ib_range_ratio:
            lines.append(str(self.ib_range_ratio))
        if self.range_expansion:
            lines.append(str(self.range_expansion))
        if self.efficiency_ratio:
            lines.append(str(self.efficiency_ratio))
        return "\n".join(lines)


# =============================================================================
# MAIN FILTER CLASS
# =============================================================================

class VolatilityEfficiencyFilter:
    """
    Filter for assessing volatility expansion and price efficiency.
    
    Combines multiple metrics to determine if market conditions
    are suitable for trading, especially for late-session entries.
    """
    
    def __init__(self, config: VolatilityConfig = None):
        self.config = config or VolatilityConfig()
    
    # -------------------------------------------------------------------------
    # Main Evaluation Method
    # -------------------------------------------------------------------------
    
    def evaluate(
        self,
        todays_candles_15min: List[Candle],
        prev_daily_stats: List[DailyStats],
        current_atr: float = None,
        current_ib_candle: Candle = None
    ) -> VolatilityFilterResult:
        """
        Evaluate all volatility and efficiency conditions.
        
        Args:
            todays_candles_15min: Today's 15-minute candles
            prev_daily_stats: Previous N days of daily stats (for ATR SMA)
            current_atr: Current 15-min ATR (if pre-calculated)
            current_ib_candle: Today's IB candle (first 15-min candle)
            
        Returns:
            VolatilityFilterResult with all metrics and trade decision
        """
        result = VolatilityFilterResult()
        cfg = self.config
        
        # Count bars elapsed
        result.bars_elapsed = len(todays_candles_15min)
        result.is_late_session = result.bars_elapsed >= cfg.late_trade_bar_threshold
        
        # Need minimum candles for calculations
        min_bars_needed = cfg.recent_bars + cfg.prior_bars
        if len(todays_candles_15min) < min_bars_needed:
            result.allow_trade = True
            result.reason = f"Early session ({result.bars_elapsed} bars) - filters not applied"
            return result
        
        # Calculate ATR Ratio
        result.atr_ratio = self.calculate_atr_ratio(
            todays_candles_15min, prev_daily_stats, current_atr
        )
        
        # Calculate IB Range Ratio
        ib_candle = current_ib_candle or (todays_candles_15min[0] if todays_candles_15min else None)
        result.ib_range_ratio = self.calculate_ib_range_ratio(
            ib_candle, prev_daily_stats
        )
        
        # Calculate Range Expansion
        result.range_expansion = self.calculate_range_expansion(todays_candles_15min)
        
        # Calculate Efficiency Ratio
        result.efficiency_ratio = self.calculate_efficiency_ratio(todays_candles_15min)
        
        # Determine volatility expansion (binary gate)
        result.vol_expanding = self._check_vol_expanding(
            result.atr_ratio, result.ib_range_ratio, result.range_expansion
        )
        
        # Apply late trade filter
        result.allow_trade, result.reason = self._apply_late_trade_filter(result)
        
        return result
    
    # -------------------------------------------------------------------------
    # ATR Ratio Calculation
    # -------------------------------------------------------------------------
    
    def calculate_atr_ratio(
        self,
        todays_candles: List[Candle],
        prev_daily_stats: List[DailyStats],
        current_atr: float = None
    ) -> Optional[ATRRatioResult]:
        """
        Get ATR ratio from pre-calculated daily stats or compute if needed.
        
        Uses:
        - daily_stats.atr_15min_ratio_10d (pre-calculated ratio)
        - Falls back to: candle.atr / mean(daily_stats.atr) if ratio not available
        """
        cfg = self.config
        
        if not prev_daily_stats:
            return None
        
        latest_stats = prev_daily_stats[0]  # Most recent day
        
        # Use pre-calculated ratio if available
        if latest_stats.atr_15min_ratio_10d and latest_stats.atr_15min_ratio_10d > 0:
            ratio = latest_stats.atr_15min_ratio_10d
            is_elevated = ratio > cfg.atr_ratio_threshold
            
            return ATRRatioResult(
                atr_today=latest_stats.atr or 0,
                atr_sma=latest_stats.atr / ratio if ratio > 0 else 0,  # Back-calculate for logging
                ratio=ratio,
                is_elevated=is_elevated
            )
        
        # Fallback: compute from candle ATR and historical daily ATR
        atr_today = current_atr or (todays_candles[-1].atr if todays_candles else None)
        
        if not atr_today or atr_today <= 0:
            logger.debug("Today's ATR not available")
            return None
        
        historical_atrs = [
            stats.atr for stats in prev_daily_stats[:cfg.atr_sma_period]
            if stats and stats.atr and stats.atr > 0
        ]
        
        if len(historical_atrs) < 3:
            logger.debug(f"Insufficient historical ATR data: {len(historical_atrs)} days")
            return None
        
        atr_sma = sum(historical_atrs) / len(historical_atrs)
        
        if atr_sma <= 0:
            return None
        
        ratio = atr_today / atr_sma
        is_elevated = ratio > cfg.atr_ratio_threshold
        
        return ATRRatioResult(
            atr_today=atr_today,
            atr_sma=atr_sma,
            ratio=ratio,
            is_elevated=is_elevated
        )
    
    # -------------------------------------------------------------------------
    # IB Range Ratio Calculation
    # -------------------------------------------------------------------------
    
    def calculate_ib_range_ratio(
        self,
        ib_candle: Candle,
        prev_daily_stats: List[DailyStats]
    ) -> Optional[IBRangeRatioResult]:
        """
        Get IB range ratio from pre-calculated daily stats or compute if needed.
        
        Uses:
        - daily_stats.ib_range_ratio_10d (pre-calculated ratio)
        - Falls back to: ib_candle range / mean(daily_stats.ib_range)
        """
        cfg = self.config
        
        if not prev_daily_stats:
            return None
        
        latest_stats = prev_daily_stats[0]  # Most recent day
        
        # Use pre-calculated ratio if available
        if latest_stats.ib_range_ratio_10d and latest_stats.ib_range_ratio_10d > 0:
            ratio = latest_stats.ib_range_ratio_10d
            is_elevated = ratio > cfg.ib_range_ratio_threshold
            
            return IBRangeRatioResult(
                ib_range=latest_stats.ib_range or 0,
                ib_range_avg=latest_stats.ib_range / ratio if ratio > 0 else 0,
                ratio=ratio,
                is_elevated=is_elevated
            )
        
        # Fallback: compute from IB candle and historical IB ranges
        if not ib_candle:
            return None
        
        ib_range_today = ib_candle.high - ib_candle.low
        
        if ib_range_today <= 0:
            return None
        
        # Get historical IB ranges
        historical_ib_ranges = [
            stats.ib_range for stats in prev_daily_stats[:cfg.atr_sma_period]
            if stats and stats.ib_range and stats.ib_range > 0
        ]
        
        if len(historical_ib_ranges) < 3:
            logger.debug(f"Insufficient historical IB range data: {len(historical_ib_ranges)} days")
            return None
        
        ib_range_avg = sum(historical_ib_ranges) / len(historical_ib_ranges)
        
        if ib_range_avg <= 0:
            return None
        
        ratio = ib_range_today / ib_range_avg
        is_elevated = ratio > cfg.ib_range_ratio_threshold
        
        return IBRangeRatioResult(
            ib_range=ib_range_today,
            ib_range_avg=ib_range_avg,
            ratio=ratio,
            is_elevated=is_elevated
        )
    
    # -------------------------------------------------------------------------
    # Range Expansion Calculation
    # -------------------------------------------------------------------------
    
    def calculate_range_expansion(
        self, 
        candles: List[Candle]
    ) -> Optional[RangeExpansionResult]:
        """
        Check if range is expanding.
        
        recent_range = mean(high - low, last 4 bars)
        prior_range = mean(high - low, previous 6 bars)
        range_expanding = recent_range > prior_range * 1.20
        """
        cfg = self.config
        total_needed = cfg.recent_bars + cfg.prior_bars
        
        if len(candles) < total_needed:
            logger.debug(f"Insufficient candles for range expansion: {len(candles)} < {total_needed}")
            return None
        
        # Recent bars (last N)
        recent_candles = candles[-cfg.recent_bars:]
        recent_ranges = [c.high - c.low for c in recent_candles]
        recent_range = sum(recent_ranges) / len(recent_ranges)
        
        # Prior bars (before recent)
        prior_start = -(cfg.recent_bars + cfg.prior_bars)
        prior_end = -cfg.recent_bars
        prior_candles = candles[prior_start:prior_end]
        prior_ranges = [c.high - c.low for c in prior_candles]
        prior_range = sum(prior_ranges) / len(prior_ranges)
        
        if prior_range <= 0:
            return None
        
        ratio = recent_range / prior_range
        is_expanding = recent_range > (prior_range * cfg.range_expansion_multiplier)
        
        return RangeExpansionResult(
            recent_range=recent_range,
            prior_range=prior_range,
            ratio=ratio,
            is_expanding=is_expanding
        )
    
    # -------------------------------------------------------------------------
    # Efficiency Ratio Calculation
    # -------------------------------------------------------------------------
    
    def calculate_efficiency_ratio(
        self, 
        candles: List[Candle],
        period: int = None
    ) -> Optional[EfficiencyRatioResult]:
        """
        Calculate Kaufman's Efficiency Ratio.
        
        ER = abs(close_now - close_n_bars_ago) / sum(abs(bar_moves))
        
        Interpretation:
        - ER > 0.55 → efficient trending movement
        - ER < 0.35 → choppy, mean-reverting
        - Between → neutral
        """
        period = period or self.config.er_period
        
        if len(candles) < period + 1:
            logger.debug(f"Insufficient candles for ER: {len(candles)} < {period + 1}")
            return None
        
        # Net movement (direction)
        close_now = candles[-1].close
        close_n_ago = candles[-(period + 1)].close
        net_movement = abs(close_now - close_n_ago)
        
        # Total movement (volatility)
        total_movement = 0.0
        for i in range(-period, 0):
            bar_move = abs(candles[i].close - candles[i - 1].close)
            total_movement += bar_move
        
        if total_movement <= 0:
            return None
        
        er_value = net_movement / total_movement
        
        # Classify
        cfg = self.config
        if er_value >= cfg.er_efficient_threshold:
            classification = "efficient"
        elif er_value <= cfg.er_chop_threshold:
            classification = "choppy"
        else:
            classification = "neutral"
        
        return EfficiencyRatioResult(
            er_value=er_value,
            net_movement=net_movement,
            total_movement=total_movement,
            classification=classification
        )
    
    # -------------------------------------------------------------------------
    # Combined Checks
    # -------------------------------------------------------------------------
    
    def _check_vol_expanding(
        self,
        atr_ratio: Optional[ATRRatioResult],
        ib_range_ratio: Optional[IBRangeRatioResult],
        range_expansion: Optional[RangeExpansionResult]
    ) -> bool:
        """
        Check volatility expansion gate.
        
        vol_expanding = (
            (atr_ratio > 1.10 OR ib_range_ratio > 1.10)
            AND range_expanding
        )
        
        Either ATR or IB range being elevated indicates volatility pickup,
        but we also want confirmation from intraday range expansion.
        """
        # Need at least one ratio and range expansion data
        if range_expansion is None:
            return False
        
        # Check if either ratio is elevated
        atr_elevated = atr_ratio is not None and atr_ratio.is_elevated
        ib_elevated = ib_range_ratio is not None and ib_range_ratio.is_elevated
        
        ratio_elevated = atr_elevated or ib_elevated
        
        # Both conditions must be met
        return ratio_elevated and range_expansion.is_expanding
    
    def _apply_late_trade_filter(
        self, 
        result: VolatilityFilterResult
    ) -> Tuple[bool, str]:
        """
        Apply late trade filter logic.
        
        Only allow late trades (after 8 bars) when:
        - ER high AND volatility expanding
        """
        cfg = self.config
        
        # Early session - always allow (filters are informational only)
        if not result.is_late_session:
            return True, "Early session - all filters pass"
        
        # Late session - apply strict filter
        er = result.efficiency_ratio
        
        # Check ER is efficient
        if er is None:
            return False, "Late session: Cannot calculate efficiency ratio"
        
        if er.classification == "choppy":
            return False, f"Late session: Market is choppy (ER={er.er_value:.3f})"
        
        if er.classification != "efficient":
            # Neutral ER - check volatility
            if not result.vol_expanding:
                return False, f"Late session: Neutral ER ({er.er_value:.3f}) without vol expansion"
        
        # Check volatility expansion for late trades
        if not result.vol_expanding:
            # Allow if ER is very efficient even without vol expansion
            if er.er_value >= 0.65:
                return True, f"Late session: Strong ER ({er.er_value:.3f}) overrides vol check"
            return False, f"Late session: ER={er.er_value:.3f} but volatility not expanding"
        
        return True, f"Late session: ER={er.er_value:.3f} efficient, volatility expanding"
    
    # -------------------------------------------------------------------------
    # Convenience Methods
    # -------------------------------------------------------------------------
    
    def is_choppy(self, candles: List[Candle]) -> bool:
        """Quick check if market is choppy."""
        er = self.calculate_efficiency_ratio(candles)
        return er is not None and er.classification == "choppy"
    
    def is_trending(self, candles: List[Candle]) -> bool:
        """Quick check if market is trending efficiently."""
        er = self.calculate_efficiency_ratio(candles)
        return er is not None and er.classification == "efficient"
    
    def get_market_condition(self, candles: List[Candle]) -> str:
        """
        Get overall market condition assessment.
        
        Returns: "trending", "expanding", "contracting", "choppy", "unknown"
        """
        er = self.calculate_efficiency_ratio(candles)
        range_exp = self.calculate_range_expansion(candles)
        
        if er is None:
            return "unknown"
        
        if er.classification == "efficient":
            if range_exp and range_exp.is_expanding:
                return "trending_expanding"
            return "trending"
        
        if er.classification == "choppy":
            return "choppy"
        
        # Neutral ER
        if range_exp and range_exp.is_expanding:
            return "expanding"
        elif range_exp and not range_exp.is_expanding:
            return "contracting"
        
        return "neutral"


# =============================================================================
# INTEGRATION HELPER
# =============================================================================

class VolatilityGate:
    """
    Simple gate interface for integration with TStrategy.
    
    Usage in TStrategy.check_entry_conditions():
        
        gate = VolatilityGate()
        if not gate.should_allow_trade(todays_candles_15min, prev_stats, current_atr, ib_candle):
            return NO_TRADE
    """
    
    def __init__(self, config: VolatilityConfig = None):
        self.filter = VolatilityEfficiencyFilter(config)
        self._last_result: Optional[VolatilityFilterResult] = None
    
    def should_allow_trade(
        self,
        todays_candles_15min: List[Candle],
        prev_daily_stats: List[DailyStats],
        current_atr: float = None,
        ib_candle: Candle = None
    ) -> bool:
        """
        Check if trade should be allowed based on volatility/efficiency.
        
        Args:
            todays_candles_15min: Today's 15-minute candles
            prev_daily_stats: Previous days' daily stats
            current_atr: Current ATR value (optional)
            ib_candle: Initial Balance candle (first 15-min candle)
        
        Returns:
            True if trade is allowed, False otherwise
        """
        self._last_result = self.filter.evaluate(
            todays_candles_15min, prev_daily_stats, current_atr, ib_candle
        )
        return self._last_result.allow_trade
    
    @property
    def last_result(self) -> Optional[VolatilityFilterResult]:
        """Get the last evaluation result for logging/debugging."""
        return self._last_result
    
    @property
    def last_reason(self) -> str:
        """Get the reason from last evaluation."""
        if self._last_result:
            return self._last_result.reason
        return "No evaluation performed"


# =============================================================================
# EXAMPLE USAGE
# =============================================================================

if __name__ == "__main__":
    # Example usage with mock data
    print("Volatility Efficiency Filter Module")
    print("=" * 50)
    
    # Create filter with custom config
    config = VolatilityConfig(
        atr_ratio_threshold=1.10,
        ib_range_ratio_threshold=1.10,
        er_efficient_threshold=0.55,
    )
    
    filter = VolatilityEfficiencyFilter(config)
    
    print("\nConfiguration:")
    print(f"  ATR Ratio Threshold: {config.atr_ratio_threshold}")
    print(f"  IB Range Ratio Threshold: {config.ib_range_ratio_threshold}")
    print(f"  Range Expansion Multiplier: {config.range_expansion_multiplier}")
    print(f"  ER Efficient Threshold: {config.er_efficient_threshold}")
    print(f"  ER Chop Threshold: {config.er_chop_threshold}")
    print(f"  Late Trade Bar Threshold: {config.late_trade_bar_threshold}")
    
    print("\n" + "=" * 50)
    print("Volatility Expansion Logic:")
    print("=" * 50)
    print("""
    vol_expanding = (
        (atr_ratio > 1.10 OR ib_range_ratio > 1.10)
        AND range_expanding
    )
    
    Where:
    - atr_ratio = ATR_15min_today / SMA(ATR_daily_10d)
      OR uses pre-calculated daily_stats.atr_15min_ratio_10d
      
    - ib_range_ratio = IB_range_today / SMA(IB_range_10d)  
      OR uses pre-calculated daily_stats.ib_range_ratio_10d
      
    - range_expanding = mean(range, last 4 bars) > mean(range, prior 6 bars) * 1.20
    
    Late Session Gate (after 8 bars):
    - Allow only when ER >= 0.55 (efficient) AND vol_expanding
    - Strong ER >= 0.65 can override vol_expanding requirement
    """)
