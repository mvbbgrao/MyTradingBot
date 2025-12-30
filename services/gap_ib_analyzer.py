import logging
from dataclasses import dataclass, asdict
from datetime import datetime, date, time, timedelta
from enum import Enum
from typing import List, Optional, Dict

import numpy as np

from services.daily_stats_service import DailyStatsService
from config.settings import (
    DATABASE_PATH, LAST_TRADING_DAY, TRADE_CONFIG_FILE, TICK_SIZE, TICKERS_FILE
)
# -------------------------------------------------------------------
# Logging
# -------------------------------------------------------------------

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


# -------------------------------------------------------------------
# Enums & dataclasses
# -------------------------------------------------------------------

class GapType(Enum):
    """Gap classification"""
    LARGE_GAP_UP = "Large Gap Up"        # > 1.5%
    MEDIUM_GAP_UP = "Medium Gap Up"      # 0.5% - 1.5%
    SMALL_GAP_UP = "Small Gap Up"        # 0.2% - 0.5%
    NO_GAP = "No Gap"                    # -0.2% to 0.2%
    SMALL_GAP_DOWN = "Small Gap Down"    # -0.5% to -0.2%
    MEDIUM_GAP_DOWN = "Medium Gap Down"  # -1.5% to -0.5%
    LARGE_GAP_DOWN = "Large Gap Down"    # < -1.5%


class IBBreakoutType(Enum):
    """IB Breakout classification"""
    STRONG_BREAKOUT_UP = "Strong Breakout Up"
    BREAKOUT_UP = "Breakout Up"
    FAILED_BREAKOUT_UP = "Failed Breakout Up"
    WITHIN_RANGE = "Within Range"
    FAILED_BREAKOUT_DOWN = "Failed Breakout Down"
    BREAKOUT_DOWN = "Breakout Down"
    STRONG_BREAKOUT_DOWN = "Strong Breakout Down"


class PatternQuality(Enum):
    """Combined pattern quality rating"""
    PREMIUM = "Premium Setup"          # Best possible setup
    EXCELLENT = "Excellent Setup"      # Very high probability
    GOOD = "Good Setup"                # Positive setup
    NEUTRAL = "Neutral"                # No clear edge
    POOR = "Poor Setup"                # Negative setup
    AVOID = "Avoid"                    # Strong negative signal


@dataclass
class GapAnalysis:
    """Detailed gap analysis"""
    gap_percent: float
    gap_type: GapType
    gap_filled: bool
    gap_fill_time: Optional[datetime]
    gap_high: float
    gap_low: float
    premarket_volume_ratio: float  # placeholder for now
    gap_quality: str               # "clean", "volatile", "partial"


@dataclass
class IBAnalysis:
    """Initial Balance (Opening Range) analysis"""
    ib_high: float
    ib_low: float
    ib_midpoint: float
    ib_range: float
    ib_range_percentile: float
    current_position: str          # "above", "within", "below"
    breakout_type: IBBreakoutType
    breakout_time: Optional[datetime]
    breakout_volume: Optional[float]
    breakout_strength: float
    ib_duration_minutes: int       # 15, 30, or 60


@dataclass
class RelativeAnalysis:
    """Relative analysis vs SPY"""
    spy_gap_percent: float
    spy_gap_type: GapType
    spy_ib_breakout: IBBreakoutType
    relative_gap: float
    gap_divergence: bool
    ib_divergence: bool
    relative_strength_score: float


@dataclass
class GapIBPattern:
    """Combined Gap + IB pattern identification"""
    pattern_name: str
    pattern_quality: PatternQuality
    entry_trigger: bool
    entry_price: Optional[float]
    stop_price: Optional[float]
    target_price: Optional[float]
    risk_reward: Optional[float]
    confidence: float
    notes: str


@dataclass
class ComprehensiveGapIBAnalysis:
    """Complete Gap + IB analysis snapshot"""
    timestamp: datetime
    ticker: str
    gap_analysis: GapAnalysis
    ib_analysis: IBAnalysis
    relative_analysis: RelativeAnalysis
    pattern: GapIBPattern
    composite_score: float
    trade_recommendation: str

    def to_dict(self):
        return {
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "ticker": self.ticker,
            "gap_analysis": asdict(self.gap_analysis),
            "ib_analysis": asdict(self.ib_analysis),
            "relative_analysis": asdict(self.relative_analysis),
            "pattern": asdict(self.pattern),
            "composite_score": self.composite_score,
            "trade_recommendation": self.trade_recommendation,
        }

# Internal daily bar type for ATR/volume calculations
@dataclass
class _DailyBar:
    day: date
    open: float
    high: float
    low: float
    close: float
    volume: int


# -------------------------------------------------------------------
# Main Analyzer
# -------------------------------------------------------------------

class GapIBAnalyzer:
    """
    Gap + IB Analyzer with:
      - Automatic daily ATR% from intraday candles
      - Automatic average daily volume from intraday candles
      - Dynamic IB duration based on ATR% & ADV
    """

    PATTERNS: Dict[str, Dict] = {
        # BULLISH PATTERNS
        "GAP_AND_GO": {
            "gap": ["MEDIUM_GAP_UP", "LARGE_GAP_UP"],
            "ib": ["BREAKOUT_UP", "STRONG_BREAKOUT_UP"],
            "quality": PatternQuality.EXCELLENT,
            "confidence": 0.75,
            "description": "Gap up with IB breakout continuation",
            "direction": "LONG",
        },
        "V_REVERSAL": {
            "gap": ["MEDIUM_GAP_DOWN", "LARGE_GAP_DOWN"],
            "ib": ["BREAKOUT_UP", "STRONG_BREAKOUT_UP"],
            "quality": PatternQuality.PREMIUM,
            "confidence": 0.80,
            "description": "Gap down with bullish IB reversal",
            "direction": "LONG",
        },
        "HIDDEN_STRENGTH": {
            "gap": ["NO_GAP", "SMALL_GAP_UP", "SMALL_GAP_DOWN"],
            "ib": ["STRONG_BREAKOUT_UP"],
            "quality": PatternQuality.EXCELLENT,
            "confidence": 0.70,
            "description": "No gap but strong IB breakout",
            "direction": "LONG",
        },
        "GAP_FILL_BOUNCE": {
            "gap": ["SMALL_GAP_DOWN", "MEDIUM_GAP_DOWN"],
            "ib": ["WITHIN_RANGE"],
            "gap_filled": True,
            "quality": PatternQuality.GOOD,
            "confidence": 0.65,
            "description": "Gap down filled, bouncing from support",
            "direction": "LONG",
        },

        # BEARISH PATTERNS
        "GAP_AND_TRAP": {
            "gap": ["MEDIUM_GAP_UP", "LARGE_GAP_UP"],
            "ib": ["BREAKOUT_DOWN", "STRONG_BREAKOUT_DOWN"],
            "quality": PatternQuality.AVOID,
            "confidence": 0.75,
            "description": "Gap up with IB breakdown - bull trap",
            "direction": "SHORT",
        },
        "BREAKDOWN_CONTINUATION": {
            "gap": ["MEDIUM_GAP_DOWN", "LARGE_GAP_DOWN"],
            "ib": ["BREAKOUT_DOWN", "STRONG_BREAKOUT_DOWN"],
            "quality": PatternQuality.AVOID,
            "confidence": 0.80,
            "description": "Gap down with continued breakdown",
            "direction": "SHORT",
        },
        "FAILED_GAP_UP": {
            "gap": ["SMALL_GAP_UP", "MEDIUM_GAP_UP"],
            "ib": ["FAILED_BREAKOUT_UP", "WITHIN_RANGE"],
            "gap_filled": True,
            "quality": PatternQuality.POOR,
            "confidence": 0.60,
            "description": "Gap up failed and filled",
            "direction": "SHORT",
        },
    }

    def __init__(
        self,
        default_ib_minutes: int = 15,
        atr_period: int = 12,
        bar_minutes: int = 15,   # timeframe of intraday candles
    ):
        self.default_ib_minutes = default_ib_minutes
        self.atr_period = atr_period
        self.bar_minutes = bar_minutes
        self.daily_stats_service = DailyStatsService(DATABASE_PATH)



    # ----------------- IB duration decision -----------------

    def determine_ib_duration(
            self,
            ticker: str,
            previous_close: float,  # yesterday's close to compute ADDV
            avg_volume: float,  # ADV (shares/day)
            atr_percent: float,  # ATR% (daily)
            has_catalyst: bool,
            current_time=None
    ) -> int:
        """
        Determine IB duration using:
        - ADDV (Average Daily Dollar Volume = ADV × previous_close)
        - ATR% (volatility regime)
        - catalyst influence

        Returns: 15 / 30 / 60 minute IB window.
        """

        # -------------------------
        # Inputs sanity
        # -------------------------
        if avg_volume is None or avg_volume <= 0:
            avg_volume = 10_000_000

        if previous_close is None or previous_close <= 0:
            previous_close = 30  # fallback

        if atr_percent is None or atr_percent <= 0:
            atr_percent = 2.0

        # -------------------------
        # ADDV = ADV × Price
        # -------------------------
        avg_dollar_volume = avg_volume * previous_close  # <-- **KEY PATCH**

        # -------------------------
        # Ultra-liquid hard overrides
        # -------------------------
        ultra_liquid = {
            "SPY", "QQQ", "IWM",
            "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "GOOG", "META", "TSLA"
        }

        if ticker.upper() in ultra_liquid:
            if has_catalyst and atr_percent >= 4.0:
                return 30
            return 15

        # -------------------------
        # Liquidity buckets (ADDV)
        # -------------------------
        # Same buckets institutions use
        if avg_dollar_volume < 20_000_000:  # < $20M/day
            liquidity_bucket = 0
        elif avg_dollar_volume < 100_000_000:  # < $100M/day
            liquidity_bucket = 1
        elif avg_dollar_volume < 500_000_000:  # < $500M/day
            liquidity_bucket = 2
        elif avg_dollar_volume < 1_000_000_000:  # < $1B/day
            liquidity_bucket = 3
        else:
            liquidity_bucket = 4  # ultra liquid

        # -------------------------
        # Volatility buckets (ATR%)
        # -------------------------
        if atr_percent < 1.5:
            vol_bucket = 0
        elif atr_percent < 3:
            vol_bucket = 1
        elif atr_percent < 5:
            vol_bucket = 2
        else:
            vol_bucket = 3

        # Catalyst → shift volatility up
        if has_catalyst:
            vol_bucket = min(vol_bucket + 1, 3)
        base_duration = 30
        # -------------------------
        # Decision logic combining both
        # -------------------------
        # Thin OR highly volatile → 60m
        if liquidity_bucket == 0:
            base_duration = 60
        if vol_bucket == 3 and liquidity_bucket <= 1:
            base_duration = 60

        # Very liquid + low vol → 15m
        if liquidity_bucket >= 2 and vol_bucket <= 1:
            base_duration = 15
            # Adjust for late entries
            if current_time:
                market_open = datetime.combine(current_time.date(), time(6, 30))
                minutes_since_open = (current_time - market_open).total_seconds() / 60

                if minutes_since_open > 60 and base_duration == 60:
                    # Already past first hour, use 30m instead
                    base_duration = 30
        # Everything else → 30m
        return base_duration

    # ----------------- Gap & IB core -----------------

    def classify_gap(self, gap_percent: float) -> GapType:
        if gap_percent > 1.5:
            return GapType.LARGE_GAP_UP
        elif gap_percent > 0.5:
            return GapType.MEDIUM_GAP_UP
        elif gap_percent > 0.2:
            return GapType.SMALL_GAP_UP
        elif gap_percent < -1.5:
            return GapType.LARGE_GAP_DOWN
        elif gap_percent < -0.5:
            return GapType.MEDIUM_GAP_DOWN
        elif gap_percent < -0.2:
            return GapType.SMALL_GAP_DOWN
        else:
            return GapType.NO_GAP

    def classify_ib_breakout(
        self,
        current_price: float,
        ib_high: float,
        ib_low: float,
        ib_range: float,
    ) -> IBBreakoutType:
        if ib_range <= 0:
            return IBBreakoutType.WITHIN_RANGE

        above_distance = (current_price - ib_high) / ib_range
        below_distance = (ib_low - current_price) / ib_range

        if above_distance > 0.5:
            return IBBreakoutType.STRONG_BREAKOUT_UP
        elif above_distance > 0:
            return IBBreakoutType.BREAKOUT_UP
        elif above_distance > -0.2 and current_price > ib_high * 0.998:
            return IBBreakoutType.FAILED_BREAKOUT_UP
        elif below_distance > 0.5:
            return IBBreakoutType.STRONG_BREAKOUT_DOWN
        elif below_distance > 0:
            return IBBreakoutType.BREAKOUT_DOWN
        elif below_distance > -0.2 and current_price < ib_low * 1.002:
            return IBBreakoutType.FAILED_BREAKOUT_DOWN
        else:
            return IBBreakoutType.WITHIN_RANGE

    def analyze_gap(self, candles: List, previous_close: float) -> Optional[GapAnalysis]:
        """
        Analyze overnight gap using *today's* first candle as market open.
        Assumes candles are intraday, chronologically ordered.
        """
        if not candles or previous_close <= 0:
            logger.error("analyze_gap: missing candles or invalid previous_close")
            return None

        current_date = candles[-1].timestamp.date()
        todays = [c for c in candles if c.timestamp.date() == current_date]

        if not todays:
            logger.error(f"analyze_gap: no candles for current date {current_date}")
            return None

        market_open = todays[0]
        open_price = market_open.open
        current_price = todays[-1].close

        gap_percent = ((open_price - previous_close) / previous_close) * 100.0
        gap_type = self.classify_gap(gap_percent)

        gap_high = max(open_price, previous_close)
        gap_low = min(open_price, previous_close)

        gap_filled = False
        gap_fill_time: Optional[datetime] = None

        if gap_type in (GapType.SMALL_GAP_UP, GapType.MEDIUM_GAP_UP, GapType.LARGE_GAP_UP):
            for c in todays:
                if c.low <= previous_close:
                    gap_filled = True
                    gap_fill_time = c.timestamp
                    break
        elif gap_type in (GapType.SMALL_GAP_DOWN, GapType.MEDIUM_GAP_DOWN, GapType.LARGE_GAP_DOWN):
            for c in todays:
                if c.high >= previous_close:
                    gap_filled = True
                    gap_fill_time = c.timestamp
                    break

        first_bar_range = market_open.high - market_open.low
        gap_size = abs(open_price - previous_close)

        if abs(gap_percent) > 0.5:
            if gap_size > 0 and first_bar_range < gap_size * 0.3:
                gap_quality = "clean"
            else:
                gap_quality = "volatile"
        else:
            gap_quality = "partial"

        logger.info(
            f"Gap Analysis: prev_close={previous_close:.2f}, open={open_price:.2f}, "
            f"gap={gap_percent:.2f}%, type={gap_type.value}, filled={gap_filled}"
        )

        return GapAnalysis(
            gap_percent=gap_percent,
            gap_type=gap_type,
            gap_filled=gap_filled,
            gap_fill_time=gap_fill_time,
            gap_high=gap_high,
            gap_low=gap_low,
            premarket_volume_ratio=1.0,
            gap_quality=gap_quality,
        )

    def analyze_ib(self, candles: List, ib_minutes: int = 30) -> Optional[IBAnalysis]:
        """
        Analyze Initial Balance (Opening Range).
        Assumes fixed bar size self.bar_minutes (e.g. 15m).
        """
        if not candles:
            logger.error("analyze_ib: no candles")
            return None

        current_date = candles[-1].timestamp.date()
        todays = [c for c in candles if c.timestamp.date() == current_date]
        if not todays:
            logger.error(f"analyze_ib: no candles for date {current_date}")
            return None

        ib_candles_count = max(1, ib_minutes // self.bar_minutes)
        ib_candles = todays[: min(ib_candles_count, len(todays))]

        if not ib_candles:
            logger.error("analyze_ib: empty IB slice")
            return None

        ib_high = max(c.high for c in ib_candles)
        ib_low = min(c.low for c in ib_candles)
        ib_mid = (ib_high + ib_low) / 2.0
        ib_range = ib_high - ib_low

        current_candle = todays[-1]
        current_price = current_candle.close

        if current_price > ib_high:
            position = "above"
        elif current_price < ib_low:
            position = "below"
        else:
            position = "within"

        breakout_candle = None
        breakout_time: Optional[datetime] = None
        breakout_volume: Optional[float] = None

        for c in todays[len(ib_candles):]:
            if c.close > ib_high:
                breakout_candle = c
                breakout_time = c.timestamp
                breakout_volume = c.volume
                break
            if c.close < ib_low:
                breakout_candle = c
                breakout_time = c.timestamp
                breakout_volume = c.volume
                break

        breakout_strength = 0.0
        if ib_range > 0:
            if position == "above":
                breakout_strength = (current_price - ib_high) / ib_range
            elif position == "below":
                breakout_strength = (ib_low - current_price) / ib_range

        breakout_type = self.classify_ib_breakout(current_price, ib_high, ib_low, ib_range)

        # Failed breakout detection
        if breakout_candle:
            idx = todays.index(breakout_candle) + 1
            for c in todays[idx:]:
                if breakout_candle.close > ib_high and c.close <= ib_high:
                    breakout_type = IBBreakoutType.FAILED_BREAKOUT_UP
                    break
                if breakout_candle.close < ib_low and c.close >= ib_low:
                    breakout_type = IBBreakoutType.FAILED_BREAKOUT_DOWN
                    break

        if current_price > 0:
            ib_pct = min(100.0, (ib_range / current_price) * 100.0 * 20.0)
        else:
            ib_pct = 50.0

        logger.info(
            f"IB Analysis: date={current_date}, ib_high={ib_high:.2f}, ib_low={ib_low:.2f}, "
            f"pos={position}, breakout={breakout_type.value}"
        )

        return IBAnalysis(
            ib_high=ib_high,
            ib_low=ib_low,
            ib_midpoint=ib_mid,
            ib_range=ib_range,
            ib_range_percentile=ib_pct,
            current_position=position,
            breakout_type=breakout_type,
            breakout_time=breakout_time,
            breakout_volume=breakout_volume,
            breakout_strength=breakout_strength,
            ib_duration_minutes=ib_minutes,
        )

    # ----------------- Pattern & scoring -----------------

    def identify_pattern(
        self,
        gap: GapAnalysis,
        ib: IBAnalysis,
        relative: RelativeAnalysis,
    ) -> GapIBPattern:
        for name, definition in self.PATTERNS.items():
            if "gap" in definition and gap.gap_type.name not in definition["gap"]:
                continue
            if "ib" in definition and ib.breakout_type.name not in definition["ib"]:
                continue
            if "gap_filled" in definition and gap.gap_filled != definition["gap_filled"]:
                continue

            quality: PatternQuality = definition["quality"]
            base_conf = float(definition["confidence"])

            if relative.relative_strength_score > 0.5:
                confidence = min(1.0, base_conf * 1.2)
            elif relative.relative_strength_score < -0.5:
                confidence = base_conf * 0.8
            else:
                confidence = base_conf

            direction = definition.get("direction", "LONG")

            entry_price = None
            stop_price = None
            target_price = None
            risk_reward = None

            if direction == "LONG" and quality in (
                PatternQuality.PREMIUM,
                PatternQuality.EXCELLENT,
                PatternQuality.GOOD,
            ):
                if ib.breakout_type in (IBBreakoutType.BREAKOUT_UP, IBBreakoutType.STRONG_BREAKOUT_UP):
                    entry_price = ib.ib_high * 1.001
                    stop_price = ib.ib_midpoint
                    target_price = ib.ib_high + ib.ib_range * 2.0
                elif ib.breakout_type == IBBreakoutType.WITHIN_RANGE and gap.gap_filled:
                    entry_price = ib.ib_midpoint
                    stop_price = ib.ib_low
                    target_price = ib.ib_high

            if entry_price and stop_price and target_price:
                risk = abs(entry_price - stop_price)
                reward = abs(target_price - entry_price)
                risk_reward = reward / risk if risk > 0 else 0.0

            entry_trigger = (
                direction == "LONG"
                and quality in (PatternQuality.PREMIUM, PatternQuality.EXCELLENT)
                and entry_price is not None
            )

            return GapIBPattern(
                pattern_name=name,
                pattern_quality=quality,
                entry_trigger=entry_trigger,
                entry_price=entry_price,
                stop_price=stop_price,
                target_price=target_price,
                risk_reward=risk_reward,
                confidence=confidence,
                notes=definition["description"],
            )

        return GapIBPattern(
            pattern_name="NO_PATTERN",
            pattern_quality=PatternQuality.NEUTRAL,
            entry_trigger=False,
            entry_price=None,
            stop_price=None,
            target_price=None,
            risk_reward=None,
            confidence=0.0,
            notes="No significant pattern detected",
        )

    def calculate_composite_score(
        self,
        gap: GapAnalysis,
        ib: IBAnalysis,
        relative: RelativeAnalysis,
        pattern: GapIBPattern,
    ) -> float:
        gap_score = 0.0
        if gap.gap_type in (GapType.MEDIUM_GAP_UP, GapType.LARGE_GAP_UP):
            gap_score = 0.5 if not gap.gap_filled else -0.3
        elif gap.gap_type in (GapType.MEDIUM_GAP_DOWN, GapType.LARGE_GAP_DOWN):
            gap_score = 0.4 if gap.gap_filled else -0.5
        elif gap.gap_type == GapType.NO_GAP:
            gap_score = 0.1

        ib_score = 0.0
        if ib.breakout_type == IBBreakoutType.STRONG_BREAKOUT_UP:
            ib_score = 0.8
        elif ib.breakout_type == IBBreakoutType.BREAKOUT_UP:
            ib_score = 0.5
        elif ib.breakout_type == IBBreakoutType.WITHIN_RANGE:
            ib_score = 0.0
        elif ib.breakout_type == IBBreakoutType.BREAKOUT_DOWN:
            ib_score = -0.5
        elif ib.breakout_type == IBBreakoutType.STRONG_BREAKOUT_DOWN:
            ib_score = -0.8

        pattern_score = 0.0
        if pattern.pattern_quality == PatternQuality.PREMIUM:
            pattern_score = 1.0
        elif pattern.pattern_quality == PatternQuality.EXCELLENT:
            pattern_score = 0.7
        elif pattern.pattern_quality == PatternQuality.GOOD:
            pattern_score = 0.4
        elif pattern.pattern_quality == PatternQuality.POOR:
            pattern_score = -0.4
        elif pattern.pattern_quality == PatternQuality.AVOID:
            pattern_score = -0.8

        composite = gap_score * 0.3 + ib_score * 0.4 + pattern_score * 0.3
        composite += relative.relative_strength_score * 0.2

        return float(np.clip(composite, -1.0, 1.0))

    # ----------------- Public API -----------------

    def analyze(
        self,
        ticker: str,
        asset_candles: List,
        spy_candles: Optional[List],
        previous_asset_close: float,
        previous_spy_close: float,
        has_catalyst: bool = False,
    ) -> ComprehensiveGapIBAnalysis:
        """
        Complete Gap + IB analysis.
        `asset_candles` and `spy_candles` are intraday (e.g. 15m) candles.
        """
        if not asset_candles:
            raise ValueError("analyze: asset_candles cannot be empty")
        avg_volume = None# ------------------------------
        # 1) Try to get ADV + ATR% from DailyStatsService
        # ------------------------------
        avg_volume: Optional[float] = None
        atr_percent: Optional[float] = None
        # Use the date of the last intraday candle as "as_of_date"
        as_of_date = asset_candles[-1].timestamp.date().isoformat()
        # Build daily series & compute ATR% and ADV from asset
        # daily_asset = self._build_daily_bars(asset_candles)

        # atr_percent = self._calculate_daily_atr_percent(daily_asset, period=self.atr_period)
        # avg_volume = self._calculate_avg_daily_volume(asset_candles, lookback_days=20)
        adv_atr = self.daily_stats_service.get_adv_and_atr_percent(
            symbol=ticker,
            as_of_date=as_of_date,
            lookback_days=10,  # your chosen window
        )
        if adv_atr is not None:
            avg_volume, atr_percent = adv_atr

        ib_duration = self.determine_ib_duration(
            ticker=ticker,
            previous_close=previous_asset_close,
            avg_volume=avg_volume,
            atr_percent=atr_percent,
            has_catalyst=has_catalyst,
            current_time = datetime.now(),
        )

        # Gap / IB for asset
        asset_gap = self.analyze_gap(asset_candles, previous_asset_close)
        if asset_gap is None:
            asset_gap = GapAnalysis(
                gap_percent=0.0,
                gap_type=GapType.NO_GAP,
                gap_filled=False,
                gap_fill_time=None,
                gap_high=previous_asset_close,
                gap_low=previous_asset_close,
                premarket_volume_ratio=1.0,
                gap_quality="partial",
            )

        asset_ib = self.analyze_ib(asset_candles, ib_duration)
        if asset_ib is None:
            last = asset_candles[-1]
            asset_ib = IBAnalysis(
                ib_high=last.high,
                ib_low=last.low,
                ib_midpoint=(last.high + last.low) / 2.0,
                ib_range=last.high - last.low,
                ib_range_percentile=50.0,
                current_position="within",
                breakout_type=IBBreakoutType.WITHIN_RANGE,
                breakout_time=None,
                breakout_volume=None,
                breakout_strength=0.0,
                ib_duration_minutes=ib_duration,
            )

        # Gap / IB for SPY (relative)
        today_spy_candles = [candle for candle in spy_candles if
                                   candle.timestamp.date() == spy_candles[-1].timestamp.date()]
        spy_gap = None
        spy_ib = None
        if spy_candles and previous_spy_close > 0:
            spy_gap = self.analyze_gap(spy_candles, previous_spy_close)
            spy_ib = self.analyze_ib(spy_candles, 30 if len(today_spy_candles) >= 2 else ib_duration  )  # SPY fixed 30m IB

        spy_gap_percent = spy_gap.gap_percent if spy_gap else 0.0
        spy_gap_type = spy_gap.gap_type if spy_gap else GapType.NO_GAP
        spy_ib_breakout = spy_ib.breakout_type if spy_ib else IBBreakoutType.WITHIN_RANGE

        relative_gap = asset_gap.gap_percent - spy_gap_percent

        gap_divergence = (
            (asset_gap.gap_type in (GapType.MEDIUM_GAP_UP, GapType.LARGE_GAP_UP) and
             spy_gap_type in (GapType.MEDIUM_GAP_DOWN, GapType.LARGE_GAP_DOWN))
            or
            (asset_gap.gap_type in (GapType.MEDIUM_GAP_DOWN, GapType.LARGE_GAP_DOWN) and
             spy_gap_type in (GapType.MEDIUM_GAP_UP, GapType.LARGE_GAP_UP))
        )

        ib_divergence = (
            asset_ib.breakout_type in (IBBreakoutType.BREAKOUT_UP, IBBreakoutType.STRONG_BREAKOUT_UP)
            and spy_ib_breakout in (IBBreakoutType.BREAKOUT_DOWN, IBBreakoutType.STRONG_BREAKOUT_DOWN)
        )

        rs_score = 0.0
        if gap_divergence:
            rs_score += 0.5 if asset_gap.gap_percent > 0 else -0.5
        if ib_divergence:
            rs_score += 0.5
        if relative_gap > 1.0:
            rs_score += 0.2
        elif relative_gap < -1.0:
            rs_score -= 0.2

        relative_strength_score = float(np.clip(rs_score, -1.0, 1.0))

        relative = RelativeAnalysis(
            spy_gap_percent=spy_gap_percent,
            spy_gap_type=spy_gap_type,
            spy_ib_breakout=spy_ib_breakout,
            relative_gap=relative_gap,
            gap_divergence=gap_divergence,
            ib_divergence=ib_divergence,
            relative_strength_score=relative_strength_score,
        )

        pattern = self.identify_pattern(asset_gap, asset_ib, relative)
        composite_score = self.calculate_composite_score(asset_gap, asset_ib, relative, pattern)

        if composite_score > 0.6 and pattern.confidence > 0.7 and pattern.entry_trigger:
            recommendation = f"STRONG BUY - {pattern.pattern_name}"
        elif composite_score > 0.3 and pattern.entry_trigger:
            recommendation = f"BUY - {pattern.pattern_name}"
        elif composite_score < -0.6 and pattern.pattern_quality in (PatternQuality.AVOID, PatternQuality.POOR):
            recommendation = f"STRONG AVOID - {pattern.pattern_name}"
        elif composite_score < -0.3:
            recommendation = f"AVOID - {pattern.pattern_name}"
        else:
            recommendation = "NEUTRAL - No clear signal"

        return ComprehensiveGapIBAnalysis(
            timestamp=asset_candles[-1].timestamp,
            ticker=ticker,
            gap_analysis=asset_gap,
            ib_analysis=asset_ib,
            relative_analysis=relative,
            pattern=pattern,
            composite_score=composite_score,
            trade_recommendation=recommendation,
        )

    def get_entry_signals(self, analysis: ComprehensiveGapIBAnalysis) -> Dict:
        if not analysis.pattern.entry_trigger:
            return {
                "action": "NO_ENTRY",
                "reason": "No valid pattern trigger",
                "pattern": analysis.pattern.pattern_name,
            }

        return {
            "action": "ENTRY",
            "pattern": analysis.pattern.pattern_name,
            "entry_price": analysis.pattern.entry_price,
            "stop_loss": analysis.pattern.stop_price,
            "target": analysis.pattern.target_price,
            "risk_reward": analysis.pattern.risk_reward,
            "confidence": analysis.pattern.confidence,
            "size_suggestion": self._calculate_position_size(analysis.pattern.confidence),
            "notes": analysis.pattern.notes,
        }

    def _calculate_position_size(self, confidence: float) -> str:
        if confidence > 0.8:
            return "Full size (100%)"
        elif confidence > 0.7:
            return "3/4 size (75%)"
        elif confidence > 0.6:
            return "Half size (50%)"
        else:
            return "Starter size (25%)"


# -------------------------------------------------------------------
# Example helper
# -------------------------------------------------------------------

def run_gap_ib_analysis(
    ticker: str,
    asset_candles: List,
    spy_candles: List,
    previous_asset_close: float,
    previous_spy_close: float,
    has_catalyst: bool = False,
):
    analyzer = GapIBAnalyzer(default_ib_minutes=30, atr_period=14, bar_minutes=15)

    analysis = analyzer.analyze(
        ticker=ticker,
        asset_candles=asset_candles,
        spy_candles=spy_candles,
        previous_asset_close=previous_asset_close,
        previous_spy_close=previous_spy_close,
        has_catalyst=has_catalyst,
    )

    signals = analyzer.get_entry_signals(analysis)

    logger.info(f"Ticker: {ticker}")
    logger.info(f"Gap: {analysis.gap_analysis.gap_type.value} ({analysis.gap_analysis.gap_percent:.2f}%)")
    logger.info(f"IB Breakout: {analysis.ib_analysis.breakout_type.value}")
    logger.info(f"Pattern: {analysis.pattern.pattern_name}")
    logger.info(f"Composite Score: {analysis.composite_score:.2f}")
    logger.info(f"Recommendation: {analysis.trade_recommendation}")

    if signals["action"] == "ENTRY":
        logger.info(f"ENTRY SIGNAL: {signals}")

    return analysis, signals
