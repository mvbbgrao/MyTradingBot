from dataclasses import dataclass
from typing import Optional, Dict, Tuple, List
from datetime import datetime
from enum import Enum, auto

import psycopg2
from psycopg2.extensions import connection as PgConnection

class EMA39Relation(Enum):
    """Relationship of daily open/close to EMA39 (daily)."""
    BOTH_ABOVE = "BOTH_ABOVE"
    BOTH_BELOW = "BOTH_BELOW"
    CROSSED_UP = "CROSSED_UP"      # Opened below, closed above
    CROSSED_DOWN = "CROSSED_DOWN"  # Opened above, closed below"

class DayColor(Enum):
    """Daily bar color classification."""
    GREEN = "GREEN"   # Close > Open
    RED = "RED"       # Close < Open
    DOJI = "DOJI"     # |Close - Open| < 0.1% of Open


class ClosePosition(Enum):
    """Where the daily close is within the day's high-low range."""
    HIGH = "HIGH"   # Top 25%
    MID = "MID"     # Middle 50%
    LOW = "LOW"     # Bottom 25%




class ADXTrendDirection(Enum):
    """Trend direction based on DI+ vs DI-."""
    UP = "UP"
    DOWN = "DOWN"


class ADXStrength(Enum):
    """ADX strength categories."""
    WEAK = "WEAK"              # < 20: No/weak trend
    EMERGING = "EMERGING"      # 20-25: Trend emerging
    STRONG = "STRONG"          # 25-50: Strong trend
    VERY_STRONG = "VERY_STRONG"  # > 50: Very strong trend

class RSIZone(Enum):
    """RSI zone classification for momentum and mean reversion signals."""
    DEEPLY_OVERSOLD = "DEEPLY_OVERSOLD"      # RSI < 20
    OVERSOLD = "OVERSOLD"                    # RSI 20-30
    LOWER_NEUTRAL = "LOWER_NEUTRAL"          # RSI 30-45
    NEUTRAL = "NEUTRAL"                      # RSI 45-55
    UPPER_NEUTRAL = "UPPER_NEUTRAL"          # RSI 55-70
    OVERBOUGHT = "OVERBOUGHT"                # RSI 70-80
    DEEPLY_OVERBOUGHT = "DEEPLY_OVERBOUGHT"  # RSI > 80


@dataclass
class DailyStats:
    """
    Daily bar with full context from daily_bars table.

    Includes: OHLCV, VWAP bands, EMAs, TrendEngine (ADX/DI),
    IB metrics, volatility ratios, and volume metrics.
    """
    symbol: str
    date: str
    etf: str
    # Core OHLCV
    open: float
    high: float
    low: float
    close: float
    volume: int
    # VWAP with bands
    vwap: Optional[float] = None
    vwap_upper: Optional[float] = None
    vwap_lower: Optional[float] = None
    # Session stats
    session_high: Optional[float] = None
    session_low: Optional[float] = None
    poc: Optional[float] = None
    # Indicators
    atr: Optional[float] = None
    rsi: Optional[float] = None  # rsi_10 in DB
    momentum: Optional[float] = None  # momentum_10 in DB
    # EMAs
    ema8: Optional[float] = None
    ema20: Optional[float] = None
    ema39: Optional[float] = None
    ema50: Optional[float] = None
    ema39_of_15min: Optional[float] = None  # Last 15-min EMA39 of the day
    # EMA slopes
    ema39_slope: Optional[float] = None
    ema50_slope: Optional[float] = None
    # TrendEngine (ADX/DI)
    adx: Optional[float] = None
    adx_sma: Optional[float] = None
    adx_slope: Optional[float] = None
    di_plus: Optional[float] = None
    di_minus: Optional[float] = None
    # IB metrics
    ib_high: Optional[float] = None
    ib_low: Optional[float] = None
    ib_range: Optional[float] = None
    ib_volume: Optional[int] = None
    # IB outcome tracking
    ib_break_up: Optional[bool] = None
    ib_break_down: Optional[bool] = None
    close_vs_ib: Optional[str] = None  # 'above' / 'within' / 'below'
    # Precomputed ratios
    atr_15min_ratio_10d: Optional[float] = None
    ib_range_ratio_10d: Optional[float] = None
    # Volume metrics
    avg_daily_volume_20: Optional[float] = None

    @property
    def color(self) -> DayColor:
        if self.open <= 0 or self.close <= 0:
            return DayColor.DOJI
        pct = (self.close - self.open) / self.open * 100.0
        if abs(pct) < 0.1:
            return DayColor.DOJI
        return DayColor.GREEN if self.close > self.open else DayColor.RED

    @property
    def close_position(self) -> ClosePosition:
        rng = self.high - self.low
        if rng <= 0:
            return ClosePosition.MID
        pos = (self.close - self.low) / rng
        if pos >= 0.75:
            return ClosePosition.HIGH
        elif pos <= 0.25:
            return ClosePosition.LOW
        return ClosePosition.MID

    @property
    def ema39_relation(self) -> EMA39Relation:
        if self.ema39_of_15min is None:
            return EMA39Relation.BOTH_ABOVE
        if self.ema39_of_15min <= 0:
            # default neutral-ish; caller can override if needed
            return EMA39Relation.BOTH_ABOVE
        open_above = self.open > self.ema39_of_15min
        close_above = self.close > self.ema39_of_15min
        if open_above and close_above:
            return EMA39Relation.BOTH_ABOVE
        if (not open_above) and (not close_above):
            return EMA39Relation.BOTH_BELOW
        if (not open_above) and close_above:
            return EMA39Relation.CROSSED_UP
        return EMA39Relation.CROSSED_DOWN

    @property
    def range_pct(self) -> float:
        if self.low <= 0:
            return 0.0
        return (self.high - self.low) / self.low * 100.0
    @property
    def is_trend_regime(self) -> bool:
        """
        Check if in trend regime based on TrendEngine criteria:
        - price > ema50
        - ema50 slope > 0 (uptrend)
        - adx > 20
        - adx rising (adx > adx_sma)
        """
        if self.close is None or self.ema50 is None or self.adx is None:
            return False

        price_above_ema50 = self.close > self.ema50
        ema50_rising = self.ema50_slope is not None and self.ema50_slope > 0
        adx_strong = self.adx > 20
        adx_rising = self.adx_sma is not None and self.adx > self.adx_sma

        return price_above_ema50 and ema50_rising and adx_strong and adx_rising

    @property
    def trend_direction(self) -> Optional[ADXTrendDirection]:
        """
        Determine trend direction based on DI+ vs DI-.
        Returns ADXTrendDirection.UP, ADXTrendDirection.DOWN, or None if data unavailable.
        """
        if self.di_plus is None or self.di_minus is None:
            return None
        return ADXTrendDirection.UP if self.di_plus > self.di_minus else ADXTrendDirection.DOWN

    @property
    def adx_strength(self) -> Optional[ADXStrength]:
        """
        Categorize ADX strength:
        - < 20: Weak/No trend
        - 20-25: Emerging trend
        - 25-50: Strong trend
        - > 50: Very strong trend
        """
        if self.adx is None:
            return None
        if self.adx < 20:
            return ADXStrength.WEAK
        elif self.adx < 25:
            return ADXStrength.EMERGING
        elif self.adx < 50:
            return ADXStrength.STRONG
        else:
            return ADXStrength.VERY_STRONG

    # =========================================================================
    # RSI Properties
    # =========================================================================

    @property
    def rsi_zone(self) -> Optional[RSIZone]:
        """Classify RSI into zones."""
        if self.rsi is None:
            return None
        if self.rsi < 20:
            return RSIZone.DEEPLY_OVERSOLD
        elif self.rsi < 30:
            return RSIZone.OVERSOLD
        elif self.rsi < 45:
            return RSIZone.LOWER_NEUTRAL
        elif self.rsi < 55:
            return RSIZone.NEUTRAL
        elif self.rsi < 70:
            return RSIZone.UPPER_NEUTRAL
        elif self.rsi < 80:
            return RSIZone.OVERBOUGHT
        else:
            return RSIZone.DEEPLY_OVERBOUGHT

    @property
    def is_rsi_oversold(self) -> bool:
        """True if RSI < 30."""
        return self.rsi is not None and self.rsi < 30

    @property
    def is_rsi_overbought(self) -> bool:
        """True if RSI > 70."""
        return self.rsi is not None and self.rsi > 70

    @property
    def is_rsi_extreme_oversold(self) -> bool:
        """True if RSI < 20."""
        return self.rsi is not None and self.rsi < 20

    @property
    def is_rsi_extreme_overbought(self) -> bool:
        """True if RSI > 80."""
        return self.rsi is not None and self.rsi > 80

    @property
    def is_rsi_neutral(self) -> bool:
        """True if RSI is in neutral zone (45-55)."""
        return self.rsi is not None and 45 <= self.rsi <= 55

    @property
    def is_rsi_bullish(self) -> bool:
        """True if RSI > 50."""
        return self.rsi is not None and self.rsi > 50

    @property
    def is_rsi_bearish(self) -> bool:
        """True if RSI < 50."""
        return self.rsi is not None and self.rsi < 50


class DailyStatsService:
    """
    Service for fetching daily bar statistics with caching.

    Caching strategy:
        - _date_cache: Batch cache by date (all symbols for a date)
        - _symbol_cache: Latest stats per symbol
        - _metrics_cache: Computed metrics (ADV, ATR%)
    """

    def __init__(self, db_path: str):
        """
        Args:
            db_path: PostgreSQL DSN string, e.g.:
                'dbname=market_data user=postgres password=xxx host=localhost port=5432'
        """
        self.db_path = db_path

        # Cache by date: {date_str -> {symbol -> DailyStats}}
        self._date_cache: Dict[str, Dict[str, DailyStats]] = {}

        # Cache latest per symbol: {symbol -> DailyStats}
        self._symbol_cache: Dict[str, DailyStats] = {}

        # Cache for previous day: {symbol -> DailyStats}
        self._prev_day_cache: Dict[str, DailyStats] = {}

        # Cache for computed metrics: {(symbol, date, lookback) -> (adv, atr%)}
        self._metrics_cache: Dict[Tuple[str, str, int], Tuple[float, float]] = {}

        # Cache for last N days: {(symbol, date, lookback) -> [DailyStats]}
        self._last_n_cache: Dict[Tuple[str, str, int], List[DailyStats]] = {}

    def _get_connection(self) -> PgConnection:
        """Create a new PostgreSQL connection."""
        return psycopg2.connect(self.db_path)

    def _get_select_columns(self) -> str:
        """Return the full SELECT column list for daily_bars queries with ETF join."""
        return """
            d.symbol, d.timestamp, d.open, d.high, d.low, d.close, d.volume,
            d.vwap, d.vwap_upper, d.vwap_lower,
            d.session_high, d.session_low, d.poc,
            d.atr, d.rsi_10, d.momentum_10,
            d.ema_8, d.ema_20, d.ema_39, d.ema_50, d.ema_39_of_15min,
            d.ema_39_slope, d.ema_50_slope,
            d.adx, d.adx_sma, d.adx_slope, d.di_plus, d.di_minus,
            d.ib_high, d.ib_low, d.ib_range, d.ib_volume,
            d.ib_break_up, d.ib_break_down, d.close_vs_ib,
            d.atr_15min_ratio_10d, d.ib_range_ratio_10d,
            d.avg_daily_volume_20,
            s.etf
        """

    def _get_from_clause(self) -> str:
        """Return the FROM clause with ETF join."""
        return """
            FROM daily_bars d
            LEFT JOIN stock_sector_etf s ON d.symbol = s.symbol
        """

    def _row_to_daily_stats(self, row: tuple) -> DailyStats:
        """
        Convert a database row to DailyStats object.

        Column order (39 columns):
            0: symbol, 1: timestamp, 2: open, 3: high, 4: low, 5: close, 6: volume,
            7: vwap, 8: vwap_upper, 9: vwap_lower,
            10: session_high, 11: session_low, 12: poc,
            13: atr, 14: rsi_10, 15: momentum_10,
            16: ema_8, 17: ema_20, 18: ema_39, 19: ema_50, 20: ema_39_of_15min,
            21: ema_39_slope, 22: ema_50_slope,
            23: adx, 24: adx_sma, 25: adx_slope, 26: di_plus, 27: di_minus,
            28: ib_high, 29: ib_low, 30: ib_range, 31: ib_volume,
            32: ib_break_up, 33: ib_break_down, 34: close_vs_ib,
            35: atr_15min_ratio_10d, 36: ib_range_ratio_10d,
            37: avg_daily_volume_20,
            38: etf
        """
        return DailyStats(
            symbol=row[0],
            date=str(row[1]),
            open=float(row[2]) if row[2] is not None else 0.0,
            high=float(row[3]) if row[3] is not None else 0.0,
            low=float(row[4]) if row[4] is not None else 0.0,
            close=float(row[5]) if row[5] is not None else 0.0,
            volume=int(row[6]) if row[6] is not None else 0,
            # VWAP with bands
            vwap=float(row[7]) if row[7] is not None else None,
            vwap_upper=float(row[8]) if row[8] is not None else None,
            vwap_lower=float(row[9]) if row[9] is not None else None,
            # Session stats
            session_high=float(row[10]) if row[10] is not None else None,
            session_low=float(row[11]) if row[11] is not None else None,
            poc=float(row[12]) if row[12] is not None else None,
            # Indicators
            atr=float(row[13]) if row[13] is not None else None,
            rsi=float(row[14]) if row[14] is not None else None,
            momentum=float(row[15]) if row[15] is not None else None,
            # EMAs
            ema8=float(row[16]) if row[16] is not None else None,
            ema20=float(row[17]) if row[17] is not None else None,
            ema39=float(row[18]) if row[18] is not None else None,
            ema50=float(row[19]) if row[19] is not None else None,
            ema39_of_15min=float(row[20]) if row[20] is not None else None,
            # EMA slopes
            ema39_slope=float(row[21]) if row[21] is not None else None,
            ema50_slope=float(row[22]) if row[22] is not None else None,
            # TrendEngine (ADX/DI)
            adx=float(row[23]) if row[23] is not None else None,
            adx_sma=float(row[24]) if row[24] is not None else None,
            adx_slope=float(row[25]) if row[25] is not None else None,
            di_plus=float(row[26]) if row[26] is not None else None,
            di_minus=float(row[27]) if row[27] is not None else None,
            # IB metrics
            ib_high=float(row[28]) if row[28] is not None else None,
            ib_low=float(row[29]) if row[29] is not None else None,
            ib_range=float(row[30]) if row[30] is not None else None,
            ib_volume=int(row[31]) if row[31] is not None else None,
            # IB outcome tracking
            ib_break_up=bool(row[32]) if row[32] is not None else None,
            ib_break_down=bool(row[33]) if row[33] is not None else None,
            close_vs_ib=row[34],
            # Precomputed ratios
            atr_15min_ratio_10d=float(row[35]) if row[35] is not None else None,
            ib_range_ratio_10d=float(row[36]) if row[36] is not None else None,
            # Volume metrics
            avg_daily_volume_20=float(row[37]) if row[37] is not None else None,
            # Sector ETF
            etf=row[38] if row[38] is not None else "SPY",  # Default to SPY
        )

    # -----------------------------------------------------------------------
    # Main API Methods
    # -----------------------------------------------------------------------

    def get_daily_stats(self, symbol: str, date: Optional[str] = None,
                        conn: PgConnection = None) -> Optional[DailyStats]:
        """
        Get daily stats for a symbol.

        Args:
            symbol: Ticker symbol (e.g., 'AAPL')
            date: 'YYYY-MM-DD' or None for most recent
            conn: Optional shared DB connection (e.g. during preload)

        Returns:
            DailyStats or None if not found

        Caching:
            - Specific date: Uses batch date cache (efficient for multiple symbols same date)
            - Most recent (date=None): Uses symbol cache
        """
        symbol = symbol.upper()

        if date is not None:
            # Specific date: use batch cache
            return self._get_stats_for_date(symbol, date)
        else:
            # Most recent: use symbol cache
            return self._get_latest_stats(symbol, conn=conn)

    def get_previous_day_stats(self, symbol: str) -> Optional[DailyStats]:
        """
        Get the previous trading day's stats (for gap analysis, etc.).

        Args:
            symbol: Ticker symbol

        Returns:
            DailyStats for previous trading day, or None if not found
        """
        symbol = symbol.upper()

        # Check cache
        if symbol in self._prev_day_cache:
            return self._prev_day_cache[symbol]

        # Query DB
        try:
            conn = self._get_connection()
            cursor = conn.cursor()

            query = f"""
                SELECT {self._get_select_columns()}
                {self._get_from_clause()}
                WHERE d.symbol = %s
                ORDER BY d.timestamp DESC
                LIMIT 1 OFFSET 1
            """
            cursor.execute(query, (symbol,))
            row = cursor.fetchone()
            cursor.close()
            conn.close()

            if not row:
                return None

            stats = self._row_to_daily_stats(row)
            self._prev_day_cache[symbol] = stats
            return stats

        except Exception as e:
            print(f"Error fetching previous day stats for {symbol}: {e}")
            return None

    def preload_date(self, date: str) -> None:
        """
        Preload all symbols for a specific date into cache.

        Useful for backtesting - call once per date, then get_daily_stats() is O(1).

        Args:
            date: 'YYYY-MM-DD'
        """
        self._load_all_symbols_for_date(date)

    def get_adv_and_atr_percent(
            self,
            symbol: str,
            as_of_date: str,
            lookback_days: int = 10,
    ) -> Optional[Tuple[float, float]]:
        """
        Get average daily volume and ATR% over last N days.

        Args:
            symbol: Ticker symbol
            as_of_date: 'YYYY-MM-DD'
            lookback_days: Number of days to look back

        Returns:
            Tuple of (average_daily_volume, average_atr_percent) or None
        """
        symbol = symbol.upper()
        key = (symbol, as_of_date, lookback_days)

        if key in self._metrics_cache:
            return self._metrics_cache[key]

        stats_list = self.load_last_n_days(symbol, as_of_date, lookback_days)

        if not stats_list:
            return None

        # Average daily volume
        volumes = [s.volume for s in stats_list if s.volume is not None]
        avg_daily_volume = float(sum(volumes) / len(volumes)) if volumes else 10_000_000.0

        # Average ATR%: atr / close * 100
        atr_percents = []
        for s in stats_list:
            if s.atr is not None and s.close not in (None, 0):
                atr_percents.append((s.atr / s.close) * 100.0)

        avg_atr_percent = float(sum(atr_percents) / len(atr_percents)) if atr_percents else 2.0

        self._metrics_cache[key] = (avg_daily_volume, avg_atr_percent)
        return self._metrics_cache[key]

    def clear_cache(self) -> None:
        """Clear all caches. Call at start of new trading day."""
        self._date_cache.clear()
        self._symbol_cache.clear()
        self._prev_day_cache.clear()
        self._metrics_cache.clear()
        self._last_n_cache.clear()

    # -----------------------------------------------------------------------
    # Internal Cache Methods
    # -----------------------------------------------------------------------

    def _get_stats_for_date(self, symbol: str, date: str) -> Optional[DailyStats]:
        """Get stats for specific symbol and date, using batch cache."""
        # Check cache
        if date in self._date_cache and symbol in self._date_cache[date]:
            return self._date_cache[date][symbol]

        # Load all symbols for this date
        self._load_all_symbols_for_date(date)

        return self._date_cache.get(date, {}).get(symbol)

    def _get_latest_stats(self, symbol: str, conn: PgConnection = None) -> Optional[DailyStats]:
        """Get most recent stats for symbol, using symbol cache."""
        # Check cache
        if symbol in self._symbol_cache:
            return self._symbol_cache[symbol]

        # Query DB for most recent
        _conn = conn or self._get_connection()
        _own_conn = conn is None

        try:
            cursor = _conn.cursor()

            query = f"""
                SELECT {self._get_select_columns()}
                {self._get_from_clause()}
                WHERE d.symbol = %s
                ORDER BY d.timestamp DESC
                LIMIT 1
            """
            cursor.execute(query, (symbol,))
            row = cursor.fetchone()
            cursor.close()
            if _own_conn:
                _conn.close()

            if not row:
                return None

            stats = self._row_to_daily_stats(row)
            self._symbol_cache[symbol] = stats
            return stats

        except Exception as e:
            print(f"Error fetching latest stats for {symbol}: {e}")
            if _own_conn and _conn:
                try:
                    _conn.close()
                except Exception:
                    pass
            return None

    def _load_all_symbols_for_date(self, date: str) -> None:
        """Load all symbols for a date into batch cache."""
        if date in self._date_cache:
            return  # Already loaded

        try:
            conn = self._get_connection()
            cursor = conn.cursor()

            query = f"""
                SELECT {self._get_select_columns()}
                {self._get_from_clause()}
                WHERE d.timestamp::date = %s
            """
            cursor.execute(query, (date,))
            rows = cursor.fetchall()
            cursor.close()
            conn.close()

            self._date_cache[date] = {}
            for row in rows:
                stats = self._row_to_daily_stats(row)
                self._date_cache[date][stats.symbol] = stats

        except Exception as e:
            print(f"Error loading stats for date {date}: {e}")
            self._date_cache[date] = {}

    def load_last_n_days(self, symbol: str, as_of_date: str, lookback_days: int,
                         conn: PgConnection = None) -> List[DailyStats]:
        """Load last N days for a symbol, with caching."""
        symbol = symbol.upper()
        key = (symbol, as_of_date, lookback_days)

        if key in self._last_n_cache:
            return self._last_n_cache[key]

        _conn = conn or self._get_connection()
        _own_conn = conn is None

        try:
            cursor = _conn.cursor()

            query = f"""
                SELECT {self._get_select_columns()}
                {self._get_from_clause()}
                WHERE d.symbol = %s AND d.timestamp::date <= %s
                ORDER BY d.timestamp DESC
                LIMIT %s
            """
            cursor.execute(query, (symbol, as_of_date, lookback_days))
            rows = cursor.fetchall()
            cursor.close()
            if _own_conn:
                _conn.close()

            result = [self._row_to_daily_stats(row) for row in rows]
            self._last_n_cache[key] = result
            return result

        except Exception as e:
            print(f"Error loading last {lookback_days} days for {symbol}: {e}")
            if _own_conn and _conn:
                try:
                    _conn.close()
                except Exception:
                    pass
            return []