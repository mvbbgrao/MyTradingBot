from dataclasses import dataclass
from datetime import datetime,time
from typing import Optional
from enum import Enum
import pytz
import sqlite3
from typing import List, Dict, Any
import aiohttp
from scipy.stats import alpha

from config.settings import (
    DATABASE_PATH, API_KEY, API_SECRET, BASE_URL,
    LOG_LEVEL, TRADERPOST_URL, TICKERS_FILE
)
@dataclass
class ZigZagState:
    uptrend: Optional[bool] = None
    tophigh: Optional[float] = None
    toplow: Optional[float] = None
    bothigh: Optional[float] = None
    botlow: Optional[float] = None
    newtop: bool = False
    newbot: bool = False
    changed: bool = False
class ZigZagSignalType(Enum):
    BOTTOM = "BOTTOM"
    TOP = "TOP"
@dataclass
class ZigZagSignal:
    timestamp: datetime
    signal_type: ZigZagSignalType
    uptrend: bool
    price: float
    resistance: Optional[float] = None
    support: Optional[float] = None

class VWAPBucket(Enum):
    AT_VWAP = "at_vwap"                      # Price at VWAP (neutral)
    INSIDE_1S = "inside_1s"                  # Within 1 std dev of VWAP
    BETWEEN_1S_2S_ABOVE = "between_1s_2s_above"  # 1-2 std dev above VWAP
    BETWEEN_1S_2S_BELOW = "between_1s_2s_below"  # 1-2 std dev below VWAP
    ABOVE_2S = "above_2s"                    # > 2 std dev above (stretched)
    BELOW_2S = "below_2s"                    # > 2 std dev below (stretched)
    NO_BANDS = "no_bands"                    # VWAP bands not available

class MMR(Enum):
    MOMENTUM_UP = "MOMENTUM_UP"  # Momentum Up
    MOMENTUM_DOWN = "MOMENTUM_DOWN"  # Momentum Down
    ROTATION_OR_BALANCE = "ROTATION_OR_BALANCE"  # Rotation / Balance
    EXHAUSTION_REVERSE_PRONE = "EXHAUSTION_REVERSE_PRONE"  # Exhaustion / Reversal-prone
    DEFENSIVE_CHOP_RISK = "DEFENSIVE_CHOP_RISK"  # Defensive / Chop-risk
@dataclass
class FlowState:
    direction: str            # "bull"|"bear"|"neutral"
    energy: float             # 0..100
    confidence: float         # 0..100 (reuse delta_confidence)
    momentum: float           # [-1,1]
    delta_trend: float        # signed slope
    weighted_delta_recent: float
    avg_bp_recent: float
    rvol: float = 1.0  # relative volume (1.0 = normal)  ← NEW
    rvol_mult: float = 1.0  # energy multiplier applied       ← NEW
@dataclass
class Candle:
    """Represents a single candlestick"""
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: int
    timeframe: int  # e.g., '5min', '15min'
    vwap: Optional[float] = None  # Volume Weighted Average Price
    vwap_upper: Optional[float] = None
    vwap_lower: Optional[float] = None
    vwap_slope : Optional[float] = None
    ema8: Optional[float] = None
    ema20: Optional[float] = None
    ema39: Optional[float] = None
    ema50: Optional[float] = None
    ema39_slope: Optional[float] = None
    ema50_slope: Optional[float] = None
    zSignal: Optional[ZigZagSignal] = None
    atr: Optional[float] = None
    supertrend: int = 0  # +1 uptrend, -1 downtrend (filled earlier)
    tsl: Optional[float] = None

    # indicator fields (filled by your ADX calculation)
    di_plus: Optional[float] = None
    di_minus: Optional[float] = None
    adx: Optional[float] = None
    adx_sma: Optional[float] = None

    swing_high: Optional[float] = None
    swing_low: Optional[float] = None

    band_width: Optional[float] = None
    band_width_pct: Optional[float] = None
    width_to_atr_ratio: Optional[float] = None
    touches_upper: bool = False
    touches_lower: bool = False
    price_vs_vwap: Optional[float] = None
    rsi : Optional[float] = None
    # =========================================================================
    # RVOL FIELDS (from candle_15min table)
    # =========================================================================
    slot_index: Optional[int] = None  # Intraday slot number (0-25 for 15min RTH)
    cum_volume: Optional[int] = None  # Cumulative volume from open
    rvol_slot_20: Optional[float] = None  # This slot vol / 20-day avg slot vol
    rvol_slot_baseline_20: Optional[float] = None  # 20-day avg volume for this slot
    rvol_cum_20: Optional[float] = None  # Cum vol / 20-day avg cum vol at this time
    rvol_cum_baseline_20: Optional[float] = None  # 20-day avg cum volume at this time
    intraday_rvol_20: Optional[float] = None  # Today vol so far / 20-day avg daily vol
    avg_daily_volume_20: Optional[float] = None  # 20-day average daily volume
    pct_of_day_typical: Optional[float] = None  # % of typical daily volume traded
    # ========= Derived 1-bar geometry (cheap, per-candle) =========
    # These let you avoid re-deriving basics for every detector.
    range: Optional[float] = None      # high - low
    body: Optional[float] = None       # abs(close - open)
    body_frac: Optional[float] = None  # body / max(range, eps)
    upper_wick: Optional[float] = None # high - max(open, close)
    lower_wick: Optional[float] = None # min(open, close) - low
    buying_pressure: Optional[float] = None  # (close - low)/range clipped to [0,1]
    momentum_score: Optional[float] = 0
    # ========= Order-flow proxies (OHLCV-only) =========
    # CLV in [-1,1]; delta_proxy = CLV * volume (Chaikin-style)
    clv: Optional[float] = None
    delta_proxy: Optional[float] = None
    vwap_delta: Optional[float] = None  # vwap - prev_vwap (requires prev vwap)
    range_delta: Optional[float] = None  # range - prev_range
    composite_delta: Optional[float] = None  # weighted combo of delta_proxy & vwap_delta
    delta_confidence: Optional[int] = None  # 0–100 confidence in delta_proxy direction
    # Rolling/cached:
    cum_delta: Optional[float] = None  # cumulative sum of delta_proxy over your chosen lookback (or since session start)

    # ========= Volume context (for “spikes” & absorption) =========
    vol_mean: Optional[float] = None   # rolling mean volume (lookback you choose)
    vol_std: Optional[float] = None    # rolling std volume
    vol_z: Optional[float] = None      # (volume - vol_mean) / max(vol_std, eps)

    cum_vol: Optional[float] = None   # cumulative volume over your chosen lookback (or since session start)

    # ========= Volatility / regime context =========
    # Helpful for “small progress vs ATR/range” checks.
    range_vs_atr: Optional[float] = None   # range / atr (if atr available)
    atr_percent_of_price: Optional[float] = None  # atr / close

    # ========= Pattern detectors (cached results) =========
    # Microstructure (2-5 bar)
    micro_pattern: Optional[str] = None        # e.g., 'inside_bar_bullish_breakout', 'two_bar_bearish_reversal', 'none'
    micro_confidence: Optional[int] = None     # 0–100

    # Absorption (1–K bar eval with volume context)
    absorption_type: Optional[str] = None      # 'buying_absorption'|'selling_absorption'|'neutral_absorption'|'none'
    absorption_strength: Optional[int] = None  # 0–100

    # Divergence (price vs delta proxy over window)
    divergence_type: Optional[str] = None      # 'bullish_divergence'|'bearish_divergence'|'none'
    divergence_strength: Optional[int] = None  # 0–100

    # ========= Summary decision (nice for downstream consumers) =========
    # A single candle can store the *current* decision/outlook computed at that bar.
    of_pattern: Optional[str] = None           # “Order Flow Positive Delta”, etc.
    of_signal: Optional[str] = None            # “Bullish bias maintained”, etc.
    direction: Optional[str] = None            # 'bullish'|'bearish'|'neutral'
    strength_label: Optional[str] = None       # 'Strong'|'Moderate'|'Weak'
    strength_score: Optional[int] = None       # 0–100 (numeric variant if you prefer scoring)

    # (Optional) housekeeping fields to know how these were computed
    lookback_used: Optional[int] = None        # e.g., divergence/volume lookback actually used
    notes: Optional[str] = None                # free-form debug/explainability text

    # ========= Order Flow Analysis Extended Fields =========
    volume_profile: Optional[Dict] = None              # Volume profile analysis data
    order_flow_imbalance: Optional[Dict] = None        # Order flow imbalance metrics
    market_structure_context: Optional[Dict] = None    # Market structure context data
    delta_confidence_components: Optional[Dict] = None # Delta confidence breakdown components
    # Added to Candle dataclass (line 171)
    flow_state: Optional[FlowState] = None  # FlowState snapshot (direction, energy, confidence, momentum, etc.)
    exhaustion_score: Optional[float] = None  # Exhaustion/stretch score (0-100)
    intraday_mmr: Optional[MMR] = None  # Intraday MMR regime classification
    effective_mmr: Optional[MMR] = None  # Combined daily + intraday MMR
    candlestick_context: Optional[Any] = None  # CandlestickContext dataclass
    pattern_confluence: Optional[bool] = None  # Pattern aligns with order flow direction
    vwap_bucket: Optional[VWAPBucket] = None  # VWAPBucket enum
    session_id: Optional[str] = None          # e.g., '2025-09-15' in exchange TZ
    in_rth: Optional[bool] = None             # True if in Regular Trading Hours
    cum_delta_session: Optional[float] = None # cumulative delta for *this* session only
    vol_mean_session: Optional[float] = None
    vol_std_session: Optional[float] = None
    vol_z_session: Optional[float] = None
    session_index: Optional[int] = None       # 0-based index within today's session


    # =========================================================================
    # RVOL PROPERTIES (convenience methods)
    # =========================================================================

    @property
    def rvol(self) -> float:
        """
        Primary RVOL metric - uses slot-based RVOL for most accurate comparison.
        Falls back to cumulative or intraday if slot not available.
        """
        if self.rvol_slot_20 is not None:
            return self.rvol_slot_20
        if self.rvol_cum_20 is not None:
            return self.rvol_cum_20
        if self.intraday_rvol_20 is not None:
            return self.intraday_rvol_20
        return 0.0

    @property
    def is_high_rvol(self) -> bool:
        """Check if RVOL >= 1.5 (moderate threshold)."""
        return self.rvol >= 1.5

    @property
    def is_very_high_rvol(self) -> bool:
        """Check if RVOL >= 2.0 (strong threshold)."""
        return self.rvol >= 2.0

    @property
    def rvol_strength(self) -> str:
        """Categorize RVOL strength."""
        r = self.rvol
        if r >= 3.0:
            return "EXTREME"
        elif r >= 2.0:
            return "VERY_HIGH"
        elif r >= 1.5:
            return "HIGH"
        elif r >= 1.0:
            return "NORMAL"
        elif r >= 0.5:
            return "LOW"
        else:
            return "VERY_LOW"

    @property
    def volume_participation(self) -> float:
        """What % of typical daily volume has traded (0-100+)."""
        if self.pct_of_day_typical is not None:
            return self.pct_of_day_typical * 100
        return 0.0
    @property
    def typical_price(self) -> float:
        """Calculate typical price (HLC/3)"""
        return (self.high + self.low + self.close) / 3
    @property
    def is_upper_wick_long(self) -> bool:
        return self.high - max(self.open, self.close) > self.range_size * 0.3


    def has_upper_wick_long(self, threshold = 0.2) -> bool:
        return self.high - max(self.open, self.close) > self.range_size * threshold


    @property
    def is_z_bull_bar(self) -> bool:
        """
        Determine if a candle is a strong bull bar.

        Args:
            avg_volume (float, optional): Average volume (to compare relative strength).
            body_threshold (float): Minimum ratio of body size to total range (default 0.6 = 60%).
            close_threshold (float): Minimum ratio of close location within range (default 0.7 = 70%).

        Returns:
            bool: True if candle qualifies as a strong bull bar, else False.
        """
        avg_volume = None
        body_threshold = 0.5
        close_threshold = 0.5
        # Avoid division by zero
        if self.high == self.low:
            return False

        # Candle characteristics
        body = self.close - self.open
        total_range = self.high - self.low

        # If candle closed lower than opened, not bullish
        if body <= 0:
            return False

        body_ratio = body / total_range
        close_position = (self.close - self.low) / total_range  # 0 = low, 1 = high

        # Volume check (if provided)
        volume_ok = True
        if self.volume is not None and avg_volume is not None:
            volume_ok = self.volume >= avg_volume

        return (body_ratio >= body_threshold) and (close_position >= close_threshold) and volume_ok

    @property
    def is_z_bear_bar(self) -> bool:
        """
        Determine if a candle is a strong bear bar.

        Args:
            avg_volume (float, optional): Average volume (to compare relative strength).
            body_threshold (float): Minimum ratio of body size to total range (default 0.5 = 50%).
            close_threshold (float): Maximum ratio of close location within range (default 0.5 = 50%).

        Returns:
            bool: True if candle qualifies as a strong bear bar, else False.
        """
        avg_volume = None
        body_threshold = 0.5
        close_threshold = 0.5

        # Avoid division by zero
        if self.high == self.low:
            return False

        # Candle characteristics
        body = self.open - self.close  # For bear bar, open should be higher than close
        total_range = self.high - self.low

        # If candle closed higher than opened, not bearish
        if body <= 0:
            return False

        body_ratio = body / total_range
        close_position = (self.close - self.low) / total_range  # 0 = low, 1 = high

        # Volume check (if provided)
        volume_ok = True
        if self.volume is not None and avg_volume is not None:
            volume_ok = self.volume >= avg_volume

        # For bear bar: body should be large AND close should be near the low
        return (body_ratio >= body_threshold) and (close_position <= close_threshold) and volume_ok
    @property
    def is_bull_bar(self) -> bool:
        """
        Check if a candle is a NEUTRAL bull bar.

        Neutral bull bar:
          - Close > Open (bullish)
          - Not strong (body% < strong threshold or close% < strong threshold)
          - Not weak   (body% >= weak threshold AND close% >= weak threshold)

        Args:
            body_strong (float): Strong body% threshold (default 0.6).
            close_strong (float): Strong close% threshold (default 0.7).
            body_weak (float): Weak body% threshold (default 0.4).
            close_weak (float): Weak close% threshold (default 0.5).

        Returns:
            bool: True if neutral bull bar, else False.
        """

        body_strong = 0.6
        close_strong = 0.7
        body_weak = 0.4
        close_weak = 0.5

        if self.high == self.low:  # avoid division by zero
            return False

        body = self.close - self.open
        rng = self.high - self.low
        body_ratio = body / rng
        close_pos = (self.close - self.low) / rng  # 0 = low, 1 = high

        if body <= 0:  # not bullish
            return False

        # Must be bullish, but not too strong or weak
        # is_not_strong = (body_ratio < body_strong or close_pos < close_strong)
        # is_not_weak = (body_ratio >= body_weak and close_pos >= close_weak)

        is_weak = (body_ratio < body_weak and close_pos < close_weak)

        return is_weak == False

    # @property
    # def is_strong_bull_bar(self) -> bool:
    #     return self.close > self.open and self.body_size > self.range_size * 0.7
    @property
    def is_strong_bull_bar(self) -> bool:
        """
        Determine if a candle is a strong bull bar.

        Args:
            avg_volume (float, optional): Average volume (to compare relative strength).
            body_threshold (float): Minimum ratio of body size to total range (default 0.6 = 60%).
            close_threshold (float): Minimum ratio of close location within range (default 0.7 = 70%).

        Returns:
            bool: True if candle qualifies as a strong bull bar, else False.
        """
        avg_volume = None
        body_threshold = 0.6
        close_threshold = 0.7
        # Avoid division by zero
        if self.high == self.low:
            return False

        # Candle characteristics
        body = self.close - self.open
        total_range = self.high - self.low

        # If candle closed lower than opened, not bullish
        if body <= 0:
            return False

        body_ratio = body / total_range
        close_position = (self.close - self.low) / total_range  # 0 = low, 1 = high

        # Volume check (if provided)
        volume_ok = True
        if self.volume is not None and avg_volume is not None:
            volume_ok = self.volume >= avg_volume

        return (body_ratio >= body_threshold) and (close_position >= close_threshold) and volume_ok

    @property
    def is_super_strong_bull_bar(self) -> bool:
        """
        Determine if a candle is a strong bull bar.

        Args:
            avg_volume (float, optional): Average volume (to compare relative strength).
            body_threshold (float): Minimum ratio of body size to total range (default 0.6 = 60%).
            close_threshold (float): Minimum ratio of close location within range (default 0.7 = 70%).

        Returns:
            bool: True if candle qualifies as a strong bull bar, else False.
        """
        avg_volume = None
        body_threshold = 0.85
        close_threshold = 0.85
        # Avoid division by zero
        if self.high == self.low:
            return False

        # Candle characteristics
        body = self.close - self.open
        total_range = self.high - self.low

        # If candle closed lower than opened, not bullish
        if body <= 0:
            return False

        body_ratio = body / total_range
        close_position = (self.close - self.low) / total_range  # 0 = low, 1 = high

        # Volume check (if provided)
        volume_ok = True
        if self.volume is not None and avg_volume is not None:
            volume_ok = self.volume >= avg_volume

        return (body_ratio >= body_threshold) and (close_position >= close_threshold) and volume_ok

    @property
    def is_bear_bar(self) -> bool:

        return self.close < self.open and (self.body_size > self.range_size * 0.5 or (self.body_size > self.range_size * 0.35 and self.is_upper_wick_long ) )


    @property
    def is_strong_bear_bar(self) -> bool:
        return self.close < self.open and self.body_size > self.range_size * 0.7

    @property
    def is_weak_bear_bar(self):
        """
        Determines if a candle qualifies as a weak bear bar based on structural characteristics.

        Parameters:
        -----------
        open_price : float
            Opening price of the candle
        high : float
            High price of the candle
        low : float
            Low price of the candle
        close : float
            Closing price of the candle

        Returns:
        --------
        dict : Contains 'is_weak_bear': bool, 'score': float (0-100), 'reasons': list
        """

        # Basic validation
        if self.close >= self.open:
            return False

        # Calculate structural metrics
        total_range = self.high - self.low
        body_size = self.open - self.close  # Positive for bear bar
        upper_wick = self.high - self.open
        lower_wick = self.close - self.low

        # Avoid division by zero
        if total_range == 0:
            return  False

        # Calculate ratios
        body_to_range_ratio = body_size / total_range
        lower_wick_to_body_ratio = lower_wick / body_size if body_size > 0 else float('inf')
        close_position = (self.close - self.low) / total_range  # 0 = at low, 1 = at high

        weakness_score = 0
        reasons = []

        # 1. Small body relative to range (weak characteristic)
        if body_to_range_ratio < 0.3:
            weakness_score += 25
            reasons.append(f'Small body ({body_to_range_ratio:.1%} of range)')
        elif body_to_range_ratio < 0.5:
            weakness_score += 15
            reasons.append(f'Moderate body size ({body_to_range_ratio:.1%} of range)')

        # 2. Long lower wick (rejection of lower prices)
        if lower_wick_to_body_ratio >= 2.0:
            weakness_score += 30
            reasons.append(f'Long lower wick ({lower_wick_to_body_ratio:.1f}x body size)')
        elif lower_wick_to_body_ratio >= 1.0:
            weakness_score += 20
            reasons.append(f'Significant lower wick ({lower_wick_to_body_ratio:.1f}x body size)')

        # 3. Closing position (recovery from lows)
        if close_position >= 0.7:
            weakness_score += 25
            reasons.append(f'Closes near highs ({close_position:.1%} of range)')
        elif close_position >= 0.5:
            weakness_score += 15
            reasons.append(f'Closes in upper half ({close_position:.1%} of range)')

        # 6. Doji-like characteristics
        if body_to_range_ratio < 0.1 and lower_wick > upper_wick:
            weakness_score += 15
            reasons.append('Doji-like with lower wick bias')

        # Final assessment
        is_weak = weakness_score >= 50  # Threshold for weak bear bar

        return is_weak

    @property
    def is_green(self) -> bool:
        return self.close > self.open

    @property
    def is_red(self) -> bool:
        return self.close < self.open

    @property
    def body_size(self) -> float:
        return abs(self.close - self.open)

    @property
    def range_size(self) -> float:
        return self.high - self.low

    @property
    def length_in_percentage_to_open(self) -> float:
        return ((self.high - self.low) / self.open) * 100 if self.open != 0 else 0.0


    def is_inside_bar(self, previous_candle: 'Candle') -> bool:
        """Check if this candle is an inside bar relative to previous candle"""
        return (self.high <= previous_candle.high and
                self.low >= previous_candle.low)
    def is_bearish_engulfing(self, previous_candle: 'Candle') -> bool:
        """Check if this candle forms a bearish engulfing pattern with the previous candle"""
        return (self.is_red and previous_candle.is_green and
                self.open > previous_candle.close and
                self.close < previous_candle.open)

    def is_insider_bar_with_overlapping_body(self, previous_candle: 'Candle', tick_size: float = 0.01) -> bool:
        """Check if this candle is an inside bar with overlapping body relative to previous candle"""
        tolerance = tick_size if self.is_upper_wick_long else 0.0

        return (self.is_inside_bar(previous_candle) and
                not (self.open > previous_candle.close + tolerance or
                     self.close < previous_candle.open))

    def is_sitting_on_support(self, support_level: float) -> bool:
        tolerance = 0.01
        on_support = (
                ((self.low - tolerance <= support_level) & (self.low + self.range_size* 0.25>= support_level) & (self.close > support_level + 2* tolerance))
        ) and self.is_bull_bar
        return on_support
        # =========================================================================
        # SERIALIZATION
        # =========================================================================

    def to_dict(self, include_none: bool = False, compact: bool = False) -> Dict[str, Any]:
        """
        Convert Candle to a plain dictionary.

        Args:
            include_none: If True, include fields with None values. Default False.
            compact: If True, exclude heavy nested dicts (volume_profile,
                     order_flow_imbalance, market_structure_context, etc.)

        Returns:
            Dict with all (or non-None) candle fields serialised to JSON-safe types.
        """
        from dataclasses import fields as dc_fields

        HEAVY_FIELDS = {
            'volume_profile', 'order_flow_imbalance',
            'market_structure_context', 'delta_confidence_components',
            'candlestick_context',
        }

        result: Dict[str, Any] = {}
        for f in dc_fields(self):
            val = getattr(self, f.name)

            # Skip None values unless explicitly requested
            if val is None and not include_none:
                continue

            # Skip heavy nested objects in compact mode
            if compact and f.name in HEAVY_FIELDS:
                continue

            # Serialise non-JSON-native types
            if isinstance(val, datetime):
                val = val.isoformat()
            elif isinstance(val, Enum):
                val = val.value
            elif hasattr(val, '__dataclass_fields__'):  # nested dataclasses (FlowState, ZigZagSignal, etc.)
                val = {
                    k: (v.isoformat() if isinstance(v, datetime)
                         else v.value if isinstance(v, Enum)
                         else v)
                    for k, v in val.__dict__.items()
                }
            elif isinstance(val, dict):
                val = val  # already a dict

            result[f.name] = val

        return result


# Run the examples
if __name__ == "__main__":
    candle = Candle(
        timestamp=datetime.now(),
        open=14.25,
        high=14.40,
        low=14.21,
        close=14.37,
        volume=12000
    )
    if candle.is_strong_bull_bar:
        print("This is a strong bull bar.")
    else:
        print("This is not a strong bull bar.")