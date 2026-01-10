"""
market_cycle_regime.py

V2 CHANGES:
- Added MODERATE_GAP_UP and MODERATE_GAP_DOWN to GapType enum
- ATR-normalized thresholds:
  * >= 1.0x ATR = LARGE
  * 0.5-1.0x ATR = MODERATE
  * 0.2-0.5x ATR = SMALL
  * < 0.2x ATR = NO_GAP
- Updated exhaustion analysis to handle moderate gaps
- Added helper functions for gap classification
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional, List, Iterable, Callable, Dict, Tuple
from datetime import datetime, date
from zoneinfo import ZoneInfo
from services.daily_stats_service import (DayColor, DailyStats, ClosePosition, EMA39Relation)
from services.candle_models import Candle, MMR
from data.models import TradeSide, VolumeBucket, MarketRegimeState


# ---------------------------------------------------------------------------
# 1) ENUMS & BASIC TYPES
# ---------------------------------------------------------------------------


class DailyTrend(Enum):
    STRONG_UP_EXTENDED = auto()
    STRONG_UP = auto()
    UP = auto()
    MODERATE_UP = auto()
    NEUTRAL = auto()
    MODERATE_DOWN = auto()
    DOWN = auto()
    STRONG_DOWN = auto()
    STRONG_DOWN_EXTENDED = auto()


class GapType(Enum):
    """
    Gap between today's open and D-1 close.

    ATR-normalized thresholds:
    - >= 1.0x ATR = LARGE
    - 0.5-1.0x ATR = MODERATE
    - 0.2-0.5x ATR = SMALL
    - < 0.2x ATR = NO_GAP

    Fixed percentage fallback:
    - > 2% = LARGE
    - 1-2% = MODERATE
    - 0.3-1% = SMALL
    - ±0.3% = NO_GAP
    """
    LARGE_GAP_UP = "LARGE_GAP_UP"
    MODERATE_GAP_UP = "MODERATE_GAP_UP"
    SMALL_GAP_UP = "SMALL_GAP_UP"
    NO_GAP = "NO_GAP"
    SMALL_GAP_DOWN = "SMALL_GAP_DOWN"
    MODERATE_GAP_DOWN = "MODERATE_GAP_DOWN"
    LARGE_GAP_DOWN = "LARGE_GAP_DOWN"


class ConsecutivePattern(Enum):
    """D-2 → D-1 pattern of daily colors."""
    FIRST_RED_AFTER_GREEN = "FIRST_RED_AFTER_GREEN"
    SECOND_CONSECUTIVE_RED = "SECOND_CONSECUTIVE_RED"
    FIRST_GREEN_AFTER_RED = "FIRST_GREEN_AFTER_RED"
    SECOND_CONSECUTIVE_GREEN = "SECOND_CONSECUTIVE_GREEN"
    MIXED = "MIXED"


class ExhaustionSignal(Enum):
    """Exhaustion/continuation signal type."""
    # Bullish signals (good for longs)
    SELLING_EXHAUSTION = "SELLING_EXHAUSTION"
    REVERSAL_START = "REVERSAL_START"
    CONTINUATION_BULL = "CONTINUATION_BULL"
    TREND_PULLBACK = "TREND_PULLBACK"

    # Bearish signals (good for shorts)
    BUYING_EXHAUSTION = "BUYING_EXHAUSTION"
    DISTRIBUTION = "DISTRIBUTION"
    CONTINUATION_BEAR = "CONTINUATION_BEAR"
    FAILED_BOUNCE = "FAILED_BOUNCE"

    # Neutral/unclear
    RELIEF_RALLY = "RELIEF_RALLY"
    WEAK_REVERSAL = "WEAK_REVERSAL"
    FIRST_PULLBACK = "FIRST_PULLBACK"
    NEUTRAL = "NEUTRAL"
    NONE = "NONE"


class TrendStrength(Enum):
    """Combined trend strength from regime + consecutive pattern."""
    STRONG_BULL = auto()
    BULL = auto()
    WEAKENING_BULL = auto()
    NEUTRAL = auto()
    WEAKENING_BEAR = auto()
    BEAR = auto()
    STRONG_BEAR = auto()


class DailyTrendRegime(Enum):
    """
    Daily trend regime based on EMA50 position and slope.
    Used by TrendEngine for regime-based strategy selection.
    """
    STRONG_UPTREND = "STRONG_UPTREND"      # price > EMA50, slope > 0, significant separation
    UPTREND = "UPTREND"                    # price > EMA50, slope > 0
    WEAK_UPTREND = "WEAK_UPTREND"          # price > EMA50, slope flat/slightly negative
    NEUTRAL = "NEUTRAL"                    # price near EMA50, flat slope
    WEAK_DOWNTREND = "WEAK_DOWNTREND"      # price < EMA50, slope flat/slightly positive
    DOWNTREND = "DOWNTREND"                # price < EMA50, slope < 0
    STRONG_DOWNTREND = "STRONG_DOWNTREND"  # price < EMA50, slope < 0, significant separation


class DirectionalRegime(Enum):
    """
    Directional regime based on ADX strength and DI+/DI- relationship.
    Used by TrendEngine to assess trend strength and direction.
    """
    STRONG_BULLISH = "STRONG_BULLISH"      # ADX > 25, DI+ > DI- by significant margin
    BULLISH = "BULLISH"                    # ADX > 20, DI+ > DI-
    WEAK_BULLISH = "WEAK_BULLISH"          # ADX < 20, DI+ > DI-
    NON_DIRECTIONAL = "NON_DIRECTIONAL"    # ADX < 20, DI+ ≈ DI-
    WEAK_BEARISH = "WEAK_BEARISH"          # ADX < 20, DI- > DI+
    BEARISH = "BEARISH"                    # ADX > 20, DI- > DI+
    STRONG_BEARISH = "STRONG_BEARISH"      # ADX > 25, DI- > DI+ by significant margin


# ---------------------------------------------------------------------------
# 2) GAP HELPER FUNCTIONS
# ---------------------------------------------------------------------------

def is_gap_down(gap_type: GapType) -> bool:
    """True if gap is any down gap (large, moderate, or small)."""
    return gap_type in {
        GapType.LARGE_GAP_DOWN,
        GapType.MODERATE_GAP_DOWN,
        GapType.SMALL_GAP_DOWN,
    }


def is_gap_up(gap_type: GapType) -> bool:
    """True if gap is any up gap (large, moderate, or small)."""
    return gap_type in {
        GapType.LARGE_GAP_UP,
        GapType.MODERATE_GAP_UP,
        GapType.SMALL_GAP_UP,
    }


def is_large_gap(gap_type: GapType) -> bool:
    """True if gap is large (either direction)."""
    return gap_type in {GapType.LARGE_GAP_UP, GapType.LARGE_GAP_DOWN}


def is_moderate_gap(gap_type: GapType) -> bool:
    """True if gap is moderate (either direction)."""
    return gap_type in {GapType.MODERATE_GAP_UP, GapType.MODERATE_GAP_DOWN}


def is_small_gap(gap_type: GapType) -> bool:
    """True if gap is small (either direction)."""
    return gap_type in {GapType.SMALL_GAP_UP, GapType.SMALL_GAP_DOWN}


def is_tradeable_gap(gap_type: GapType) -> bool:
    """
    True if gap is generally tradeable without special conditions.

    NO_GAP and SMALL gaps are always tradeable.
    MODERATE and LARGE gaps need additional confirmation.
    """
    return gap_type in {
        GapType.NO_GAP,
        GapType.SMALL_GAP_UP,
        GapType.SMALL_GAP_DOWN,
    }


def gap_direction(gap_type: GapType) -> int:
    """
    Returns gap direction as int.

    +1 = up gap
    -1 = down gap
     0 = no gap
    """
    if is_gap_up(gap_type):
        return 1
    elif is_gap_down(gap_type):
        return -1
    return 0


def gap_severity(gap_type: GapType) -> int:
    """
    Returns gap severity as int (0-3).

    0 = NO_GAP
    1 = SMALL
    2 = MODERATE
    3 = LARGE
    """
    if gap_type == GapType.NO_GAP:
        return 0
    elif is_small_gap(gap_type):
        return 1
    elif is_moderate_gap(gap_type):
        return 2
    elif is_large_gap(gap_type):
        return 3
    return 0


# ---------------------------------------------------------------------------
# 3) GAP CLASSIFICATION
# ---------------------------------------------------------------------------

@dataclass
class GapThresholds:
    """
    Configurable thresholds for gap classification.

    ATR-normalized thresholds (primary):
    - gap_atr_ratio >= large_atr_threshold = LARGE
    - gap_atr_ratio >= moderate_atr_threshold = MODERATE
    - gap_atr_ratio >= small_atr_threshold = SMALL
    - gap_atr_ratio < small_atr_threshold = NO_GAP

    Fixed percentage thresholds (fallback when ATR unavailable):
    - gap_pct >= large_pct_threshold = LARGE
    - gap_pct >= moderate_pct_threshold = MODERATE
    - gap_pct >= small_pct_threshold = SMALL
    - gap_pct < small_pct_threshold = NO_GAP
    """
    # ATR-normalized thresholds
    large_atr_threshold: float = 1.0      # >= 1.0x ATR = LARGE
    moderate_atr_threshold: float = 0.5   # >= 0.5x ATR = MODERATE
    small_atr_threshold: float = 0.2      # >= 0.2x ATR = SMALL

    # Fixed percentage thresholds (fallback)
    large_pct_threshold: float = 2.0      # >= 2% = LARGE
    moderate_pct_threshold: float = 1.0   # >= 1% = MODERATE
    small_pct_threshold: float = 0.3      # >= 0.3% = SMALL


def classify_gap(
    gap_pct: float,
    atr_pct: Optional[float] = None,
    thresholds: Optional[GapThresholds] = None,
) -> GapType:
    """
    Classify gap size using ATR-normalized thresholds.

    Args:
        gap_pct: Gap as percentage of price (can be negative)
        atr_pct: ATR as percentage of price (for normalization)
        thresholds: Custom thresholds (uses defaults if None)

    Returns:
        GapType enum value
    """
    if thresholds is None:
        thresholds = GapThresholds()

    abs_gap = abs(gap_pct)
    is_up = gap_pct > 0

    # Primary: ATR-normalized classification
    if atr_pct is not None and atr_pct > 0:
        gap_atr_ratio = abs_gap / atr_pct

        if gap_atr_ratio >= thresholds.large_atr_threshold:
            return GapType.LARGE_GAP_UP if is_up else GapType.LARGE_GAP_DOWN
        elif gap_atr_ratio >= thresholds.moderate_atr_threshold:
            return GapType.MODERATE_GAP_UP if is_up else GapType.MODERATE_GAP_DOWN
        elif gap_atr_ratio >= thresholds.small_atr_threshold:
            return GapType.SMALL_GAP_UP if is_up else GapType.SMALL_GAP_DOWN
        else:
            return GapType.NO_GAP

    # Fallback: Fixed percentage thresholds
    if abs_gap >= thresholds.large_pct_threshold:
        return GapType.LARGE_GAP_UP if is_up else GapType.LARGE_GAP_DOWN
    elif abs_gap >= thresholds.moderate_pct_threshold:
        return GapType.MODERATE_GAP_UP if is_up else GapType.MODERATE_GAP_DOWN
    elif abs_gap >= thresholds.small_pct_threshold:
        return GapType.SMALL_GAP_UP if is_up else GapType.SMALL_GAP_DOWN
    else:
        return GapType.NO_GAP

# ---------------------------------------------------------------------------
# 4) TREND  CLASSIFICATION (EMA50 + ADX based)
# ---------------------------------------------------------------------------

def compute_daily_trend_regime(
    close: Optional[float],
    ema50: Optional[float],
    ema50_slope: Optional[float],
    atr: Optional[float] = None,
) -> DailyTrendRegime:
    """
    Classify daily trend regime based on EMA50 position and slope.

    Args:
        close: Current close price
        ema50: EMA(50) value
        ema50_slope: 3-day slope of EMA50
        atr: ATR for determining significance threshold (optional)

    Returns:
        DailyTrendRegime classification
    """
    if close is None or ema50 is None:
        return DailyTrendRegime.NEUTRAL

    # Calculate price distance from EMA50 as percentage
    pct_from_ema = ((close - ema50) / ema50) * 100 if ema50 != 0 else 0

    # Slope threshold
    slope_threshold = 0.05  # Default threshold for "significant" slope
    significant_distance = 2.0  # 2% from EMA50 considered significant

    slope = ema50_slope if ema50_slope is not None else 0

    if close > ema50:
        # Above EMA50
        if slope > slope_threshold:
            if pct_from_ema > significant_distance:
                return DailyTrendRegime.STRONG_UPTREND
            return DailyTrendRegime.UPTREND
        elif slope > -slope_threshold:
            return DailyTrendRegime.WEAK_UPTREND
        else:
            return DailyTrendRegime.WEAK_UPTREND  # Price above but slope negative = caution
    elif close < ema50:
        # Below EMA50
        if slope < -slope_threshold:
            if pct_from_ema < -significant_distance:
                return DailyTrendRegime.STRONG_DOWNTREND
            return DailyTrendRegime.DOWNTREND
        elif slope < slope_threshold:
            return DailyTrendRegime.WEAK_DOWNTREND
        else:
            return DailyTrendRegime.WEAK_DOWNTREND  # Price below but slope positive = potential reversal
    else:
        return DailyTrendRegime.NEUTRAL


def compute_directional_regime(
    adx: Optional[float],
    di_plus: Optional[float],
    di_minus: Optional[float],
    adx_slope: Optional[float] = None,
) -> DirectionalRegime:
    """
    Classify directional regime based on ADX and DI+/DI-.

    Args:
        adx: ADX value
        di_plus: +DI value
        di_minus: -DI value
        adx_slope: 3-day slope of ADX (optional, for momentum)

    Returns:
        DirectionalRegime classification
    """
    if adx is None or di_plus is None or di_minus is None:
        return DirectionalRegime.NON_DIRECTIONAL

    di_diff = di_plus - di_minus
    significant_di_diff = 5.0  # DI difference threshold for "strong"

    if adx < 20:
        # Weak trend
        if abs(di_diff) < significant_di_diff:
            return DirectionalRegime.NON_DIRECTIONAL
        elif di_plus > di_minus:
            return DirectionalRegime.WEAK_BULLISH
        else:
            return DirectionalRegime.WEAK_BEARISH
    elif adx < 25:
        # Moderate trend
        if di_plus > di_minus:
            return DirectionalRegime.BULLISH
        else:
            return DirectionalRegime.BEARISH
    else:
        # Strong trend (ADX >= 25)
        if di_plus > di_minus:
            if di_diff > significant_di_diff * 2:
                return DirectionalRegime.STRONG_BULLISH
            return DirectionalRegime.BULLISH
        else:
            if di_diff < -significant_di_diff * 2:
                return DirectionalRegime.STRONG_BEARISH
            return DirectionalRegime.BEARISH

# ---------------------------------------------------------------------------
# 4) DAILY TREND HELPERS
# ---------------------------------------------------------------------------

def compute_ema_gap_strength(ema8: float, ema20: float, atr: float) -> float:
    """Compute EMA gap as multiple of ATR."""
    if atr <= 0:
        return 0.0
    return abs(ema8 - ema20) / atr


def compute_daily_trend(
    prev_day: DailyStats,
    prev_prev_day: Optional[DailyStats] = None,
) -> DailyTrend:
    """Compute daily trend from EMA8/EMA20 relationship."""
    ema8 = prev_day.ema8
    ema20 = prev_day.ema20
    close = prev_day.close
    open_ = prev_day.open
    high = prev_day.high
    low = prev_day.low
    atr = prev_day.atr

    if ema8 is None or ema20 is None or atr is None:
        return DailyTrend.NEUTRAL

    ema_gap = abs(ema8 - ema20) / max(ema20, 1e-6) * 100
    ema8_above = ema8 > ema20
    ema8_below = ema8 < ema20

    # Slope calculation
    ema8_slope_atr = 0.0
    if prev_prev_day and prev_prev_day.ema8:
        ema8_slope_atr = (ema8 - prev_prev_day.ema8) / atr

    # Range & close position
    day_range = high - low
    tr_vs_atr = day_range / atr if atr > 0 else 0

    width = high - low
    if width > 0:
        lower_third = low + width / 3
        upper_third = low + 2 * width / 3
        if close >= upper_third:
            close_pos = "upper"
        elif close <= lower_third:
            close_pos = "lower"
        else:
            close_pos = "middle"
    else:
        close_pos = "middle"

    body_up = close > open_
    body_down = close < open_

    # Price deviation from EMA8
    ema8_dev = (close - ema8) / atr

    # Overextension check
    extension_flags = 0
    if tr_vs_atr >= 1.4:
        extension_flags += 1
    if abs(ema8_dev) > 2:
        extension_flags += 1
    if ema8_slope_atr > 0.5:
        extension_flags += 1

    # Classification
    if ema8_above:
        if close_pos == "upper" and tr_vs_atr >= 0.8 and body_up and extension_flags >= 2:
            return DailyTrend.STRONG_UP_EXTENDED
        if close_pos == "upper" and tr_vs_atr >= 0.8 and body_up and ema_gap >= 0.6:
            return DailyTrend.STRONG_UP
        if ema_gap >= 0.3 and close_pos in {"upper", "middle"} and body_up:
            return DailyTrend.MODERATE_UP
        return DailyTrend.UP

    if ema8_below:
        if close_pos == "lower" and tr_vs_atr >= 0.8 and body_down and extension_flags >= 2:
            return DailyTrend.STRONG_DOWN_EXTENDED
        if close_pos == "lower" and tr_vs_atr >= 0.8 and body_down and ema_gap >= 0.6:
            return DailyTrend.STRONG_DOWN
        if ema_gap >= 0.3 and close_pos in {"lower", "middle"} and body_down:
            return DailyTrend.MODERATE_DOWN
        return DailyTrend.DOWN

    return DailyTrend.NEUTRAL

def compute_volume_bucket(
    d1: DailyStats,
    avg_volume_20d: Optional[float],
) -> VolumeBucket:
    """
    ETF volume bucket using relative volume vs 20-day average.
    """
    if avg_volume_20d is None or avg_volume_20d <= 0:
        return VolumeBucket.MEDIUM

    rel_vol = d1.volume / avg_volume_20d

    if rel_vol < 0.6:
        return VolumeBucket.VERY_LOW
    if rel_vol < 0.85:
        return VolumeBucket.LOW
    if rel_vol < 1.15:
        return VolumeBucket.MEDIUM
    if rel_vol < 1.5:
        return VolumeBucket.HIGH
    return VolumeBucket.VERY_HIGH
# ---------------------------------------------------------------------------
# 5) INTRADAY REGIME STATE MACHINE
# ---------------------------------------------------------------------------

@dataclass
class RegimeContext:
    """Mutable state for the intraday regime engine."""
    state: MarketRegimeState = MarketRegimeState.RANGE
    last_close: Optional[float] = None
    last_ema39: Optional[float] = None
    debug_notes: List[str] = field(default_factory=list)
    above_count: Optional[int] = 0
    below_count: Optional[int] = 0


def _compute_cross_flags(
    prev_close: Optional[float],
    prev_ema: Optional[float],
    close: float,
    ema: float,
) -> Tuple[bool, bool]:
    """Detect crosses vs EMA39 for a single candle step."""
    if prev_close is None or prev_ema is None:
        return False, False
    cross_up = (prev_close < prev_ema) and (close > ema)
    cross_down = (prev_close > prev_ema) and (close < ema)
    return cross_up, cross_down


class IntradayRegimeEngine:
    """Intraday EMA39 state machine for 15m candles."""

    def step(
        self,
        ctx: RegimeContext,
        candle: Candle,
        is_first_in_session: bool,
        is_last_in_session: bool,
    ) -> RegimeContext:
        close = candle.close
        ema = candle.ema39
        if ema <= 0:
            ctx.last_close = close
            ctx.last_ema39 = ema
            return ctx

        prev_close = ctx.last_close
        prev_ema = ctx.last_ema39 if ctx.last_ema39 is not None else ema
        cross_up, cross_down = _compute_cross_flags(prev_close, prev_ema, close, ema)

        above = close > ema
        below = close < ema
        st = ctx.state

        # Session open: confirm transitions
        if is_first_in_session:
            if st == MarketRegimeState.BULL_TRANSITION and below:
                st = MarketRegimeState.BEAR
                ctx.debug_notes.append(f"{candle.timestamp}: confirm BEAR start")
            elif st == MarketRegimeState.BEAR_TRANSITION and above:
                st = MarketRegimeState.BULL
                ctx.debug_notes.append(f"{candle.timestamp}: confirm BULL start")

        # Intraday transitions
        if st == MarketRegimeState.RANGE:
            if cross_up and above:
                st = MarketRegimeState.BULL
            elif cross_down and below:
                st = MarketRegimeState.BEAR

        elif st == MarketRegimeState.BULL:
            if cross_down and below:
                st = MarketRegimeState.BULL_TRANSITION

        elif st == MarketRegimeState.BULL_TRANSITION:
            if cross_up and above:
                st = MarketRegimeState.BULL
            elif is_last_in_session and below:
                st = MarketRegimeState.BEAR_TRANSITION

        elif st == MarketRegimeState.BEAR:
            if cross_up and above:
                st = MarketRegimeState.BEAR_TRANSITION

        elif st == MarketRegimeState.BEAR_TRANSITION:
            if cross_down and below:
                st = MarketRegimeState.BEAR
            elif is_last_in_session and above:
                st = MarketRegimeState.BULL_TRANSITION

        ctx.state = st
        ctx.last_close = close
        ctx.last_ema39 = ema
        return ctx

    def run_for_equity_pst(
        self,
        candles: Iterable[Candle],
    ) -> List[Tuple[Candle, MarketRegimeState]]:
        """Run regime engine for US equity sessions (PST timezone)."""
        tz_pst = ZoneInfo("America/Los_Angeles")
        sorted_candles = sorted(candles, key=lambda c: c.timestamp)

        ctx = RegimeContext()
        out: List[Tuple[Candle, MarketRegimeState]] = []
        pending: List[Candle] = []
        last_session_date: Optional[date] = None

        def flush_session():
            nonlocal ctx, pending, out
            if not pending:
                return
            n = len(pending)
            for i, c in enumerate(pending):
                is_first = (i == 0)
                is_last = (i == n - 1)
                ctx = self.step(ctx, c, is_first, is_last)
                out.append((c, ctx.state))
            pending.clear()

        for c in sorted_candles:
            session_date = c.timestamp.astimezone(tz_pst).date()
            if last_session_date is None:
                last_session_date = session_date
            elif session_date != last_session_date:
                flush_session()
                last_session_date = session_date
            pending.append(c)

        flush_session()
        return out

    def run_for_equity_pst_eod(
        self,
        d1_date: date,
        candles: Iterable[Candle],
    ) -> MarketRegimeState:
        """Get EOD regime state for a specific PST date."""
        tz_pst = ZoneInfo("America/Los_Angeles")
        day_candles = [
            c for c in candles
            if c.timestamp.astimezone(tz_pst).date() == d1_date
        ]

        if not day_candles:
            return MarketRegimeState.RANGE

        regimes = self.run_for_equity_pst(day_candles)
        _, eod_regime = regimes[-1]
        return eod_regime


# ---------------------------------------------------------------------------
# 6) EXHAUSTION ANALYSIS (Updated for MODERATE gaps)
# ---------------------------------------------------------------------------

class ExhaustionAnalyzer:
    """
    Analyzes market exhaustion signals for both long and short setups.

    Updated to handle MODERATE gaps as intermediate between SMALL and LARGE.
    """

    def analyze(
        self,
        side: TradeSide,
        consecutive: ConsecutivePattern,
        gap_type: GapType,
        intraday_regime: MarketRegimeState,
        d1_range_pct: float,
    ) -> Tuple[float, ExhaustionSignal]:
        """Analyze exhaustion for a given side."""
        if side == TradeSide.LONG:
            return self._analyze_long(consecutive, gap_type, intraday_regime, d1_range_pct)
        else:
            return self._analyze_short(consecutive, gap_type, intraday_regime, d1_range_pct)

    def _analyze_long(
        self,
        consecutive: ConsecutivePattern,
        gap_type: GapType,
        intraday_regime: MarketRegimeState,
        d1_range_pct: float,
    ) -> Tuple[float, ExhaustionSignal]:
        """Analyze exhaustion signals for LONG setups."""
        score = 0.5
        signal = ExhaustionSignal.NEUTRAL

        # === SELLING EXHAUSTION (BEST LONG) ===
        if consecutive == ConsecutivePattern.SECOND_CONSECUTIVE_RED:
            if gap_type == GapType.LARGE_GAP_DOWN:
                score = 0.95
                signal = ExhaustionSignal.SELLING_EXHAUSTION
            elif gap_type == GapType.MODERATE_GAP_DOWN:
                score = 0.90
                signal = ExhaustionSignal.SELLING_EXHAUSTION
            elif gap_type == GapType.SMALL_GAP_DOWN:
                score = 0.85
                signal = ExhaustionSignal.SELLING_EXHAUSTION
            elif is_gap_up(gap_type):
                score = 0.5
                signal = ExhaustionSignal.RELIEF_RALLY
            else:  # NO_GAP
                score = 0.7
                signal = ExhaustionSignal.SELLING_EXHAUSTION

        # === REVERSAL START (GOOD LONG) ===
        elif consecutive == ConsecutivePattern.FIRST_GREEN_AFTER_RED:
            if gap_type == GapType.LARGE_GAP_UP:
                score = 0.85
                signal = ExhaustionSignal.REVERSAL_START
            elif gap_type == GapType.MODERATE_GAP_UP:
                score = 0.82
                signal = ExhaustionSignal.REVERSAL_START
            elif gap_type == GapType.SMALL_GAP_UP:
                score = 0.8
                signal = ExhaustionSignal.REVERSAL_START
            elif is_gap_down(gap_type):
                score = 0.4
                signal = ExhaustionSignal.WEAK_REVERSAL
            else:  # NO_GAP
                score = 0.65
                signal = ExhaustionSignal.REVERSAL_START

        # === FIRST PULLBACK (MODERATE LONG) ===
        elif consecutive == ConsecutivePattern.FIRST_RED_AFTER_GREEN:
            if is_gap_down(gap_type):
                score = 0.65
                signal = ExhaustionSignal.FIRST_PULLBACK
            elif is_gap_up(gap_type):
                score = 0.3
                signal = ExhaustionSignal.DISTRIBUTION
            else:  # NO_GAP
                score = 0.55
                signal = ExhaustionSignal.FIRST_PULLBACK

        # === BUYING EXHAUSTION (AVOID LONG) ===
        elif consecutive == ConsecutivePattern.SECOND_CONSECUTIVE_GREEN:
            if gap_type == GapType.LARGE_GAP_UP:
                score = 0.15
                signal = ExhaustionSignal.BUYING_EXHAUSTION
            elif gap_type == GapType.MODERATE_GAP_UP:
                score = 0.25
                signal = ExhaustionSignal.BUYING_EXHAUSTION
            elif gap_type == GapType.SMALL_GAP_UP:
                score = 0.45
                signal = ExhaustionSignal.CONTINUATION_BULL
            elif is_gap_down(gap_type):
                score = 0.6
                signal = ExhaustionSignal.TREND_PULLBACK
            else:  # NO_GAP
                score = 0.55
                signal = ExhaustionSignal.CONTINUATION_BULL

        else:  # MIXED
            score = 0.5
            signal = ExhaustionSignal.NEUTRAL

        score = self._apply_adjustments_long(score, signal, intraday_regime, d1_range_pct)
        return min(1.0, max(0.0, score)), signal

    def _analyze_short(
        self,
        consecutive: ConsecutivePattern,
        gap_type: GapType,
        intraday_regime: MarketRegimeState,
        d1_range_pct: float,
    ) -> Tuple[float, ExhaustionSignal]:
        """Analyze exhaustion signals for SHORT setups."""
        score = 0.5
        signal = ExhaustionSignal.NEUTRAL

        # === BUYING EXHAUSTION (BEST SHORT) ===
        if consecutive == ConsecutivePattern.SECOND_CONSECUTIVE_GREEN:
            if gap_type == GapType.LARGE_GAP_UP:
                score = 0.95
                signal = ExhaustionSignal.BUYING_EXHAUSTION
            elif gap_type == GapType.MODERATE_GAP_UP:
                score = 0.90
                signal = ExhaustionSignal.BUYING_EXHAUSTION
            elif gap_type == GapType.SMALL_GAP_UP:
                score = 0.85
                signal = ExhaustionSignal.BUYING_EXHAUSTION
            elif is_gap_down(gap_type):
                score = 0.5
                signal = ExhaustionSignal.TREND_PULLBACK
            else:  # NO_GAP
                score = 0.7
                signal = ExhaustionSignal.BUYING_EXHAUSTION

        # === DISTRIBUTION (GOOD SHORT) ===
        elif consecutive == ConsecutivePattern.FIRST_RED_AFTER_GREEN:
            if gap_type == GapType.LARGE_GAP_UP:
                score = 0.88
                signal = ExhaustionSignal.DISTRIBUTION
            elif gap_type == GapType.MODERATE_GAP_UP:
                score = 0.85
                signal = ExhaustionSignal.DISTRIBUTION
            elif gap_type == GapType.SMALL_GAP_UP:
                score = 0.80
                signal = ExhaustionSignal.DISTRIBUTION
            elif is_gap_down(gap_type):
                score = 0.7
                signal = ExhaustionSignal.REVERSAL_START
            else:  # NO_GAP
                score = 0.65
                signal = ExhaustionSignal.DISTRIBUTION

        # === FAILED BOUNCE (GOOD SHORT) ===
        elif consecutive == ConsecutivePattern.FIRST_GREEN_AFTER_RED:
            if is_gap_down(gap_type):
                score = 0.85
                signal = ExhaustionSignal.FAILED_BOUNCE
            elif is_gap_up(gap_type):
                score = 0.3
                signal = ExhaustionSignal.REVERSAL_START
            else:  # NO_GAP
                score = 0.5
                signal = ExhaustionSignal.NEUTRAL

        # === SELLING EXHAUSTION (AVOID SHORT) ===
        elif consecutive == ConsecutivePattern.SECOND_CONSECUTIVE_RED:
            if gap_type == GapType.LARGE_GAP_DOWN:
                score = 0.15
                signal = ExhaustionSignal.SELLING_EXHAUSTION
            elif gap_type == GapType.MODERATE_GAP_DOWN:
                score = 0.25
                signal = ExhaustionSignal.SELLING_EXHAUSTION
            elif gap_type == GapType.SMALL_GAP_DOWN:
                score = 0.4
                signal = ExhaustionSignal.SELLING_EXHAUSTION
            elif is_gap_up(gap_type):
                score = 0.55
                signal = ExhaustionSignal.RELIEF_RALLY
            else:  # NO_GAP
                score = 0.5
                signal = ExhaustionSignal.CONTINUATION_BEAR

        else:  # MIXED
            score = 0.5
            signal = ExhaustionSignal.NEUTRAL

        score = self._apply_adjustments_short(score, signal, intraday_regime, d1_range_pct)
        return min(1.0, max(0.0, score)), signal

    def _apply_adjustments_long(
        self,
        score: float,
        signal: ExhaustionSignal,
        regime: MarketRegimeState,
        d1_range_pct: float,
    ) -> float:
        """Apply regime and range adjustments for long setups."""
        if d1_range_pct > 5.0:
            if signal == ExhaustionSignal.SELLING_EXHAUSTION:
                score += 0.05
            elif signal == ExhaustionSignal.BUYING_EXHAUSTION:
                score -= 0.05

        if regime == MarketRegimeState.BULL:
            if signal in {ExhaustionSignal.FIRST_PULLBACK, ExhaustionSignal.TREND_PULLBACK}:
                score += 0.1
            elif signal == ExhaustionSignal.BUYING_EXHAUSTION:
                score -= 0.05
        elif regime == MarketRegimeState.BEAR:
            if signal == ExhaustionSignal.SELLING_EXHAUSTION:
                score += 0.1
            elif signal in {ExhaustionSignal.FIRST_PULLBACK, ExhaustionSignal.CONTINUATION_BULL}:
                score -= 0.15
        elif regime == MarketRegimeState.BULL_TRANSITION:
            if signal == ExhaustionSignal.FIRST_PULLBACK:
                score -= 0.1
        elif regime == MarketRegimeState.BEAR_TRANSITION:
            if signal == ExhaustionSignal.REVERSAL_START:
                score += 0.1

        return score

    def _apply_adjustments_short(
        self,
        score: float,
        signal: ExhaustionSignal,
        regime: MarketRegimeState,
        d1_range_pct: float,
    ) -> float:
        """Apply regime and range adjustments for short setups."""
        if d1_range_pct > 5.0:
            if signal == ExhaustionSignal.BUYING_EXHAUSTION:
                score += 0.05
            elif signal == ExhaustionSignal.SELLING_EXHAUSTION:
                score -= 0.05

        if regime == MarketRegimeState.BEAR:
            if signal in {ExhaustionSignal.FAILED_BOUNCE, ExhaustionSignal.CONTINUATION_BEAR}:
                score += 0.1
            elif signal == ExhaustionSignal.SELLING_EXHAUSTION:
                score -= 0.05
        elif regime == MarketRegimeState.BULL:
            if signal == ExhaustionSignal.BUYING_EXHAUSTION:
                score += 0.1
            elif signal in {ExhaustionSignal.DISTRIBUTION, ExhaustionSignal.FAILED_BOUNCE}:
                score -= 0.15
        elif regime == MarketRegimeState.BEAR_TRANSITION:
            if signal == ExhaustionSignal.DISTRIBUTION:
                score -= 0.1
        elif regime == MarketRegimeState.BULL_TRANSITION:
            if signal == ExhaustionSignal.DISTRIBUTION:
                score += 0.1

        return score


# ---------------------------------------------------------------------------
# 7) TREND STRENGTH ANALYZER
# ---------------------------------------------------------------------------

class TrendStrengthAnalyzer:
    """Combines regime + consecutive pattern into trend strength."""

    def analyze(
        self,
        regime: MarketRegimeState,
        consecutive: ConsecutivePattern,
    ) -> TrendStrength:
        if regime == MarketRegimeState.BULL:
            if consecutive == ConsecutivePattern.SECOND_CONSECUTIVE_GREEN:
                return TrendStrength.STRONG_BULL
            return TrendStrength.BULL
        elif regime == MarketRegimeState.BULL_TRANSITION:
            return TrendStrength.WEAKENING_BULL
        elif regime == MarketRegimeState.BEAR:
            if consecutive == ConsecutivePattern.SECOND_CONSECUTIVE_RED:
                return TrendStrength.STRONG_BEAR
            return TrendStrength.BEAR
        elif regime == MarketRegimeState.BEAR_TRANSITION:
            return TrendStrength.WEAKENING_BEAR
        return TrendStrength.NEUTRAL


# ---------------------------------------------------------------------------
# 8) CYCLE RESULT DATACLASS
# ---------------------------------------------------------------------------

@dataclass
class CycleResult:
    """Complete cycle analysis result."""
    # Basic classifications
    gap_type: GapType
    consecutive_pattern: ConsecutivePattern
    d1_color: DayColor
    d2_color: DayColor
    d1_close_position: ClosePosition
    d1_ema39_relation: EMA39Relation

    # Numeric values
    gap_pct: float
    gap_atr_ratio: Optional[float]  # Gap as multiple of ATR
    atr_pct: Optional[float]
    two_day_change_pct: float
    d1_range_pct: float

    # Regime + trend
    intraday_regime: MarketRegimeState
    trend_strength: TrendStrength
    daily_trend: DailyTrend

    # Trend regime classifications (EMA50 + ADX based)
    daily_trend_regime: DailyTrendRegime
    directional_regime: DirectionalRegime

    # Scores
    cycle_score: float
    long_opportunity: float
    short_opportunity: float

    # Exhaustion signals
    long_exhaustion_signal: ExhaustionSignal
    short_exhaustion_signal: ExhaustionSignal
    long_exhaustion_score: float
    short_exhaustion_score: float

    # Derived flags
    consecutive_red_days: int
    consecutive_green_days: int

    volume_bucket: VolumeBucket
    mmr: MMR
    signals: List[str]

    @property
    def is_trend_engine_candidate(self) -> bool:
        """Check if suitable for TrendEngine strategies."""
        bullish_trend = self.daily_trend_regime in {
            DailyTrendRegime.STRONG_UPTREND,
            DailyTrendRegime.UPTREND,
        }
        bullish_directional = self.directional_regime in {
            DirectionalRegime.STRONG_BULLISH,
            DirectionalRegime.BULLISH,
        }
        return bullish_trend and bullish_directional

    @property
    def is_structure_engine_candidate(self) -> bool:
        """Check if suitable for StructureEngine strategies."""
        range_trend = self.daily_trend_regime in {
            DailyTrendRegime.WEAK_UPTREND,
            DailyTrendRegime.NEUTRAL,
            DailyTrendRegime.WEAK_DOWNTREND,
        }
        weak_directional = self.directional_regime in {
            DirectionalRegime.WEAK_BULLISH,
            DirectionalRegime.NON_DIRECTIONAL,
            DirectionalRegime.WEAK_BEARISH,
        }
        return range_trend or weak_directional

    @property
    def selling_exhaustion(self) -> bool:
        return self.long_exhaustion_signal == ExhaustionSignal.SELLING_EXHAUSTION

    @property
    def buying_exhaustion(self) -> bool:
        return self.short_exhaustion_signal == ExhaustionSignal.BUYING_EXHAUSTION

    @property
    def is_large_gap(self) -> bool:
        return is_large_gap(self.gap_type)

    @property
    def is_moderate_gap(self) -> bool:
        return is_moderate_gap(self.gap_type)

    @property
    def is_small_gap(self) -> bool:
        return is_small_gap(self.gap_type)

    @property
    def is_tradeable_gap(self) -> bool:
        return is_tradeable_gap(self.gap_type)



    def to_dict(self) -> Dict[str, object]:
        return {
            "gap_type": self.gap_type.value,
            "gap_pct": self.gap_pct,
            "gap_atr_ratio": self.gap_atr_ratio,
            "atr_pct": self.atr_pct,
            "consecutive_pattern": self.consecutive_pattern.value,
            "d1_color": self.d1_color.value,
            "d2_color": self.d2_color.value,
            "d1_close_position": self.d1_close_position.value,
            "d1_ema39_relation": self.d1_ema39_relation.value,
            "two_day_change_pct": self.two_day_change_pct,
            "d1_range_pct": self.d1_range_pct,
            "intraday_regime": self.intraday_regime.name,
            "trend_strength": self.trend_strength.name,
            "daily_trend": self.daily_trend.name,
            "cycle_score": self.cycle_score,
            "long_opportunity": self.long_opportunity,
            "short_opportunity": self.short_opportunity,
            "long_exhaustion_signal": self.long_exhaustion_signal.value,
            "short_exhaustion_signal": self.short_exhaustion_signal.value,
            "long_exhaustion_score": self.long_exhaustion_score,
            "short_exhaustion_score": self.short_exhaustion_score,
            "consecutive_red_days": self.consecutive_red_days,
            "consecutive_green_days": self.consecutive_green_days,
            "selling_exhaustion": self.selling_exhaustion,
            "buying_exhaustion": self.buying_exhaustion,
            "is_large_gap": self.is_large_gap,
            "is_moderate_gap": self.is_moderate_gap,
            "is_tradeable_gap": self.is_tradeable_gap,
            "signals": self.signals,
        }

    # ... existing fields ...

    def write_to(self, notes: List[str]) -> None:
        """
        Append all cycle analysis results to notes list with MCR: prefix.

        Args:
            notes: List to append formatted notes to
        """
        # Gap analysis
        if self.gap_atr_ratio is not None:
            notes.append(
                f"MCR: gap={self.gap_type.value} "
                f"(pct={self.gap_pct:+.2f}%, atr_ratio={self.gap_atr_ratio:.2f}x)"
            )
        else:
            notes.append(f"MCR: gap={self.gap_type.value} (pct={self.gap_pct:+.2f}%)")

        # Daily context
        notes.append(f"MCR: d1_color={self.d1_color.value}, d2_color={self.d2_color.value}")
        notes.append(f"MCR: consecutive_pattern={self.consecutive_pattern.value}")
        notes.append(f"MCR: d1_close_position={self.d1_close_position.value}")
        notes.append(f"MCR: d1_ema39_relation={self.d1_ema39_relation.value}")

        if self.two_day_change_pct != 0:
            notes.append(f"MCR: two_day_change={self.two_day_change_pct:+.2f}%")

        notes.append(f"MCR: d1_range={self.d1_range_pct:.2f}%")

        # Regime & trend
        notes.append(f"MCR: intraday_regime={self.intraday_regime.name}")
        notes.append(f"MCR: trend_strength={self.trend_strength.name}")
        notes.append(f"MCR: daily_trend={self.daily_trend.name}")

        # Consecutive days
        if self.consecutive_red_days > 0:
            notes.append(f"MCR: consecutive_red_days={self.consecutive_red_days}")
        if self.consecutive_green_days > 0:
            notes.append(f"MCR: consecutive_green_days={self.consecutive_green_days}")

        # Scores
        notes.append(f"MCR: cycle_score={self.cycle_score:+.2f}")
        notes.append(f"MCR: long_opportunity={self.long_opportunity:.2f}")
        notes.append(f"MCR: short_opportunity={self.short_opportunity:.2f}")

        # Exhaustion signals
        notes.append(
            f"MCR: long_signal={self.long_exhaustion_signal.value} "
            f"(score={self.long_exhaustion_score:.2f})"
        )
        notes.append(
            f"MCR: short_signal={self.short_exhaustion_signal.value} "
            f"(score={self.short_exhaustion_score:.2f})"
        )
        notes.append(f"MCR: volume_bucket={self.volume_bucket.name}")
        notes.append(f"MCR: MMR={self.mmr.name}")
        # Alerts
        # if self.selling_exhaustion:
        #     notes.append("MCR: ⚡ SELLING_EXHAUSTION (best long setup)")
        # if self.buying_exhaustion:
        #     notes.append("MCR: ⚡ BUYING_EXHAUSTION (best short setup)")
        #
        # if self.long_opportunity >= 0.8:
        #     notes.append("MCR: long_opportunity=HIGH")
        # elif self.long_opportunity <= 0.3:
        #     notes.append("MCR: long_opportunity=LOW")
        #
        # if self.short_opportunity >= 0.8:
        #     notes.append("MCR: short_opportunity=HIGH")
        # elif self.short_opportunity <= 0.3:
        #     notes.append("MCR: short_opportunity=LOW")
        #
        # # Gap tradability
        # if self.is_large_gap:
        #     notes.append("MCR: LARGE_GAP (needs confirmation)")
        # elif self.is_moderate_gap:
        #     notes.append("MCR: MODERATE_GAP (watch for confirmation)")
        # Engine routing
        # if self.is_trend_engine_candidate:
        #     notes.append("MCR: TREND_ENGINE_CANDIDATE")
        # if self.is_structure_engine_candidate:
        #     notes.append("MCR: STRUCTURE_ENGINE_CANDIDATE")

# ---------------------------------------------------------------------------
# 9) MARKET CYCLE REGIME ANALYZER
# ---------------------------------------------------------------------------

class MarketCycleRegime:
    """
    Daily market cycle analyzer.

    Uses D-1/D-2 daily stats + today's open + intraday regime to compute:
    - Gap classification (with MODERATE tier)
    - Exhaustion signals
    - Opportunity scores
    - Cycle score
    """

    def __init__(self, gap_thresholds: Optional[GapThresholds] = None):
        self.gap_thresholds = gap_thresholds or GapThresholds()
        self.exhaustion_analyzer = ExhaustionAnalyzer()
        self.trend_analyzer = TrendStrengthAnalyzer()

    def analyze(
        self,
        today_open: float,
        prev_list_of_daily_stats: List[DailyStats],
        intraday_regime: MarketRegimeState,
        signals: Optional[List[str]] = None,
    ) -> CycleResult:
        if signals is None:
            signals = []

        prev_day = prev_list_of_daily_stats[0]
        prev_prev_day = prev_list_of_daily_stats[1] if len(prev_list_of_daily_stats) > 1 else None

        # 1) Gap analysis
        gap_pct = self._calc_gap(today_open, prev_day.close)
        atr = getattr(prev_day, 'atr', None)
        prev_close = prev_day.close
        atr_pct = (atr / prev_close * 100.0) if (atr and prev_close and prev_close > 0) else None
        gap_type = classify_gap(gap_pct, atr_pct, self.gap_thresholds)
        gap_atr_ratio = abs(gap_pct) / atr_pct if (atr_pct and atr_pct > 0) else None

        # 2) Consecutive pattern
        if prev_prev_day:
            consecutive = self._consecutive_pattern(prev_day, prev_prev_day)
            two_day_change = (
                (prev_day.close - prev_prev_day.open) / prev_prev_day.open * 100.0
                if prev_prev_day.open > 0 else 0.0
            )
        else:
            consecutive = ConsecutivePattern.MIXED
            two_day_change = 0.0

        # 3) D-1 stats
        d1_color = prev_day.color
        d2_color = prev_prev_day.color if prev_prev_day else DayColor.DOJI
        d1_close_pos = prev_day.close_position
        d1_ema_rel = prev_day.ema39_relation
        d1_range = prev_day.range_pct

        # 4) Consecutive counts
        consecutive_red = self._count_consecutive_red(prev_day, prev_prev_day)
        consecutive_green = self._count_consecutive_green(prev_day, prev_prev_day)

        # 5) Trend analysis
        trend_strength = self.trend_analyzer.analyze(intraday_regime, consecutive)
        daily_trend = compute_daily_trend(prev_day, prev_prev_day)

        # 6) TrendEngine regime analysis (EMA50 + ADX based)
        daily_trend_regime = compute_daily_trend_regime(
            close=prev_day.close,
            ema50=getattr(prev_day, 'ema50', None),
            ema50_slope=getattr(prev_day, 'ema50_slope', None),
            atr=prev_day.atr,
        )

        directional_regime = compute_directional_regime(
            adx=getattr(prev_day, 'adx', None),
            di_plus=getattr(prev_day, 'di_plus', None),
            di_minus=getattr(prev_day, 'di_minus', None),
            adx_slope=getattr(prev_day, 'adx_slope', None),
        )

        # 7) Exhaustion analysis
        long_score, long_signal = self.exhaustion_analyzer.analyze(
            side=TradeSide.LONG,
            consecutive=consecutive,
            gap_type=gap_type,
            intraday_regime=intraday_regime,
            d1_range_pct=d1_range,
        )

        short_score, short_signal = self.exhaustion_analyzer.analyze(
            side=TradeSide.SHORT,
            consecutive=consecutive,
            gap_type=gap_type,
            intraday_regime=intraday_regime,
            d1_range_pct=d1_range,
        )

        # 8) Cycle score
        cycle_score = self._compute_cycle_score(
            gap_type=gap_type,
            consecutive=consecutive,
            d1=prev_day,
            intraday_regime=intraday_regime,
        )

        # 8) Volume bucket
        volume_bucket = compute_volume_bucket(
            d1=prev_day,
            avg_volume_20d=getattr(prev_day, 'avg_volume_20d', None))

        # 10) MMR classification
        mmr = self.compute_mmr(
            daily_trend=daily_trend,
            etf_vol_bucket=volume_bucket,
            intraday_regime=intraday_regime,
            long_score=long_score,
            long_sig=long_signal,
            short_score=short_score,
            short_sig=short_signal,
        )



        # Build result
        result = CycleResult(
            gap_type=gap_type,
            consecutive_pattern=consecutive,
            d1_color=d1_color,
            d2_color=d2_color,
            d1_close_position=d1_close_pos,
            d1_ema39_relation=d1_ema_rel,
            gap_pct=gap_pct,
            gap_atr_ratio=gap_atr_ratio,
            atr_pct=atr_pct,
            two_day_change_pct=two_day_change,
            d1_range_pct=d1_range,
            intraday_regime=intraday_regime,
            trend_strength=trend_strength,
            daily_trend=daily_trend,
            daily_trend_regime=daily_trend_regime,
            directional_regime=directional_regime,
            cycle_score=cycle_score,
            long_opportunity=long_score,
            short_opportunity=short_score,
            long_exhaustion_signal=long_signal,
            short_exhaustion_signal=short_signal,
            long_exhaustion_score=long_score,
            short_exhaustion_score=short_score,
            consecutive_red_days=consecutive_red,
            consecutive_green_days=consecutive_green,
            volume_bucket=volume_bucket,
            mmr=mmr,
            signals=signals,
        )

        # Write to notes if provided
        result.write_to(signals)

        return result

    def compute_mmr(
            self,
            daily_trend: DailyTrend,
            etf_vol_bucket: VolumeBucket,
            intraday_regime: MarketRegimeState,
            long_score: float,
            long_sig: ExhaustionSignal,
            short_score: float,
            short_sig: ExhaustionSignal,
    ) -> MMR:
        vol = etf_vol_bucket
        trend = daily_trend
        intraday = intraday_regime

        # FIX: use both signals (assuming long_sig can carry buying exhaustion too, adapt if needed)
        selling_exhaustion = (long_sig == ExhaustionSignal.SELLING_EXHAUSTION) or (
                short_sig == ExhaustionSignal.SELLING_EXHAUSTION
        )
        buying_exhaustion = (long_sig == ExhaustionSignal.BUYING_EXHAUSTION) or (
                short_sig == ExhaustionSignal.BUYING_EXHAUSTION
        )

        bullish_daily = trend in {
            DailyTrend.STRONG_UP, DailyTrend.STRONG_UP_EXTENDED,
            DailyTrend.UP, DailyTrend.MODERATE_UP
        }
        bearish_daily = trend in {
            DailyTrend.STRONG_DOWN, DailyTrend.STRONG_DOWN_EXTENDED,
            DailyTrend.DOWN, DailyTrend.MODERATE_DOWN
        }

        bull_intraday = intraday in {MarketRegimeState.BULL, MarketRegimeState.BULL_TRANSITION}
        bear_intraday = intraday in {MarketRegimeState.BEAR, MarketRegimeState.BEAR_TRANSITION}
        range_intraday = (intraday == MarketRegimeState.RANGE)

        # 1) MMR-E: defensive chop risk (low vol / range)
        if vol == VolumeBucket.VERY_LOW or (range_intraday and vol in {VolumeBucket.LOW, VolumeBucket.MEDIUM}):
            return MMR.DEFENSIVE_CHOP_RISK

        # 2) MMR-A / MMR-B: momentum (alignment + opportunity)
        # Allow VERY_HIGH here too (ignition can be VERY_HIGH)
        if vol in {VolumeBucket.HIGH, VolumeBucket.VERY_HIGH} and bull_intraday and bullish_daily and long_score >= 0.6:
            # but if explicit exhaustion present, prefer D
            if buying_exhaustion:
                return MMR.EXHAUSTION_REVERSE_PRONE
            return MMR.MOMENTUM_UP

        if vol in {VolumeBucket.HIGH, VolumeBucket.VERY_HIGH} and bear_intraday and bearish_daily and short_score >= 0.65:
            if selling_exhaustion:
                return MMR.EXHAUSTION_REVERSE_PRONE
            return MMR.MOMENTUM_DOWN

        # 3) MMR-D: exhaustion / reversal-prone (explicit exhaustion signals)
        if buying_exhaustion or selling_exhaustion:
            return MMR.EXHAUSTION_REVERSE_PRONE

        # 4) Default: rotation / balance
        return MMR.ROTATION_OR_BALANCE
    def _calc_gap(self, today_open: float, prev_close: float) -> float:
        if prev_close <= 0:
            return 0.0
        return (today_open - prev_close) / prev_close * 100.0

    def _consecutive_pattern(self, d1: DailyStats, d2: DailyStats) -> ConsecutivePattern:
        c1 = d1.color
        c2 = d2.color

        if c1 == DayColor.DOJI or c2 == DayColor.DOJI:
            return ConsecutivePattern.MIXED
        if c2 == DayColor.GREEN and c1 == DayColor.RED:
            return ConsecutivePattern.FIRST_RED_AFTER_GREEN
        if c2 == DayColor.RED and c1 == DayColor.RED:
            return ConsecutivePattern.SECOND_CONSECUTIVE_RED
        if c2 == DayColor.RED and c1 == DayColor.GREEN:
            return ConsecutivePattern.FIRST_GREEN_AFTER_RED
        if c2 == DayColor.GREEN and c1 == DayColor.GREEN:
            return ConsecutivePattern.SECOND_CONSECUTIVE_GREEN
        return ConsecutivePattern.MIXED

    def _count_consecutive_red(self, d1: DailyStats, d2: Optional[DailyStats]) -> int:
        count = 0
        if d1.color == DayColor.RED:
            count += 1
            if d2 and d2.color == DayColor.RED:
                count += 1
        return count

    def _count_consecutive_green(self, d1: DailyStats, d2: Optional[DailyStats]) -> int:
        count = 0
        if d1.color == DayColor.GREEN:
            count += 1
            if d2 and d2.color == DayColor.GREEN:
                count += 1
        return count

    def _compute_cycle_score(
        self,
        gap_type: GapType,
        consecutive: ConsecutivePattern,
        d1: DailyStats,
        intraday_regime: MarketRegimeState,
    ) -> float:
        """Compute overall cycle score [-1, +1]."""
        score = 0.0

        # Daily color
        if d1.color == DayColor.GREEN:
            score += 0.2
        elif d1.color == DayColor.RED:
            score -= 0.2

        # EMA39 relation
        ema_contrib = {
            EMA39Relation.BOTH_ABOVE: 0.3,
            EMA39Relation.CROSSED_UP: 0.2,
            EMA39Relation.CROSSED_DOWN: -0.2,
            EMA39Relation.BOTH_BELOW: -0.3,
        }.get(d1.ema39_relation, 0.0)
        score += ema_contrib

        # Intraday regime
        regime_contrib = {
            MarketRegimeState.BULL: 0.3,
            MarketRegimeState.BULL_TRANSITION: 0.1,
            MarketRegimeState.BEAR_TRANSITION: -0.1,
            MarketRegimeState.BEAR: -0.3,
            MarketRegimeState.RANGE: 0.0,
        }.get(intraday_regime, 0.0)
        score += regime_contrib

        # Gap contribution (updated for MODERATE)
        gap_contrib = {
            GapType.LARGE_GAP_UP: 0.12,
            GapType.MODERATE_GAP_UP: 0.08,
            GapType.SMALL_GAP_UP: 0.05,
            GapType.NO_GAP: 0.0,
            GapType.SMALL_GAP_DOWN: -0.05,
            GapType.MODERATE_GAP_DOWN: -0.08,
            GapType.LARGE_GAP_DOWN: -0.12,
        }.get(gap_type, 0.0)
        score += gap_contrib

        # Consecutive pattern
        pattern_contrib = {
            ConsecutivePattern.SECOND_CONSECUTIVE_GREEN: 0.15,
            ConsecutivePattern.FIRST_GREEN_AFTER_RED: 0.1,
            ConsecutivePattern.FIRST_RED_AFTER_GREEN: -0.1,
            ConsecutivePattern.SECOND_CONSECUTIVE_RED: -0.15,
            ConsecutivePattern.MIXED: 0.0,
        }.get(consecutive, 0.0)
        score += pattern_contrib

        return max(-1.0, min(1.0, score))