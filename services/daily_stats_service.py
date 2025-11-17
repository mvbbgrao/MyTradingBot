from dataclasses import dataclass
from typing import Optional, Dict, Tuple, List

import psycopg2
from psycopg2.extensions import connection as PgConnection


@dataclass
class DailyStats:
    symbol: str
    date: str
    open: float
    high: float
    low: float
    close: float
    volume: int
    vwap: Optional[float]
    session_high: Optional[float]
    session_low: Optional[float]
    poc: Optional[float]
    atr: Optional[float]
    rsi: Optional[float]
    vwap_upper: Optional[float]
    vwap_lower: Optional[float]


class DailyStatsService:
    def __init__(self, db_path: str):
        """
        db_path is now treated as a PostgreSQL DSN, e.g.:
        'dbname=market_data user=postgres password=xxx host=localhost port=5432'
        """
        self.db_path = db_path
        self._cache: Dict[str, Dict[str, DailyStats]] = {}
        # Cache of aggregated metrics:
        # key = (symbol, as_of_date, lookback)
        # value = (avg_daily_volume, avg_atr_percent)
        self._metrics_cache: Dict[Tuple[str, str, int], Tuple[float, float]] = {}

    def _get_connection(self) -> PgConnection:
        """Create a new PostgreSQL connection."""
        return psycopg2.connect(self.db_path)

    def load_stats_for_date(self, date: str):
        """
        Load all symbols' stats for a given date (YYYY-MM-DD) into cache.

        In Postgres we use `timestamp::date = %s` so `date` can be a plain date string.
        """
        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute(
            '''
            SELECT symbol,
                   timestamp,
                   open,
                   high,
                   low,
                   close,
                   volume,
                   vwap,
                   session_high,
                   session_low,
                   poc,
                   atr,
                   rsi_10,
                   vwap_upper,
                   vwap_lower
            FROM daily_bars
            WHERE timestamp::date = %s
            ''',
            (date,)
        )
        rows = cursor.fetchall()

        cursor.close()
        conn.close()

        stats: Dict[str, DailyStats] = {}
        for row in rows:
            # row[1] is a datetime; if you really want just YYYY-MM-DD,
            # you can cast: date_str = row[1].date().isoformat()
            stats[row[0]] = DailyStats(
                symbol=row[0],
                date=str(row[1]),
                open=row[2],
                high=row[3],
                low=row[4],
                close=row[5],
                volume=row[6],
                vwap=row[7],
                session_high=row[8],
                session_low=row[9],
                poc=row[10],
                atr=row[11],
                rsi=row[12],
                vwap_upper=row[13],
                vwap_lower=row[14],
            )

        self._cache[date] = stats

    def get_day_stats(self, date: str, symbol: str) -> Optional[DailyStats]:
        """
        Get stats for a given symbol on a given date.

        Args:
            date: 'YYYY-MM-DD'
            symbol: e.g. 'SPY'
        """
        if date not in self._cache:
            self.load_stats_for_date(date)
        return self._cache[date].get(symbol)

        # ---------------- new methods (Postgres) ----------------

    def _load_last_n_days_for_symbol(
            self,
            symbol: str,
            as_of_date: str,
            lookback_days: int,
    ) -> List[DailyStats]:
        """
        Load last N days for a symbol up to (and including) as_of_date.
        Returns rows ordered from most recent -> older.

        Uses `timestamp::date <= %s` so `as_of_date` can be 'YYYY-MM-DD'.
        """
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(
            '''
            SELECT symbol, timestamp, open, high, low, close, volume, vwap, session_high, session_low, poc, atr, rsi_10, vwap_upper, vwap_lower
            FROM daily_bars
            WHERE symbol = %s
              AND timestamp :: date <= %s
            ORDER BY timestamp DESC
                LIMIT %s
            ''',
            (symbol, as_of_date, lookback_days),
        )
        rows = cursor.fetchall()
        cursor.close()
        conn.close()

        stats_list: List[DailyStats] = []
        for row in rows:
            stats_list.append(
                DailyStats(
                    symbol=row[0],
                    date=str(row[1]),
                    open=row[2],
                    high=row[3],
                    low=row[4],
                    close=row[5],
                    volume=row[6],
                    vwap=row[7],
                    session_high=row[8],
                    session_low=row[9],
                    poc=row[10],
                    atr=row[11],
                    rsi=row[12],
                    vwap_upper=row[13],
                    vwap_lower=row[14],
                )
            )

        return stats_list

    def get_adv_and_atr_percent(
            self,
            symbol: str,
            as_of_date: str,
            lookback_days: int = 10,
    ) -> Optional[Tuple[float, float]]:
        """
        Returns (average_daily_volume, average_atr_percent) over last N days
        for a symbol up to as_of_date (inclusive).

        Results are cached by (symbol, as_of_date, lookback_days).
        """
        key = (symbol, as_of_date, lookback_days)
        if key in self._metrics_cache:
            return self._metrics_cache[key]

        stats_list = self._load_last_n_days_for_symbol(
            symbol=symbol,
            as_of_date=as_of_date,
            lookback_days=lookback_days,
        )

        if not stats_list:
            return None

        # Average daily volume
        volumes = [s.volume for s in stats_list if s.volume is not None]
        if volumes:
            avg_daily_volume = float(sum(volumes) / len(volumes))
        else:
            avg_daily_volume = 10_000_000.0  # fallback

        # Average ATR% over the lookback:
        # atr% for each day = atr / close * 100
        atr_percents = []
        for s in stats_list:
            if s.atr is not None and s.close not in (None, 0):
                atr_percents.append((s.atr / s.close) * 100.0)

        if atr_percents:
            avg_atr_percent = float(sum(atr_percents) / len(atr_percents))
        else:
            avg_atr_percent = 2.0  # fallback

        self._metrics_cache[key] = (avg_daily_volume, avg_atr_percent)
        return self._metrics_cache[key]
