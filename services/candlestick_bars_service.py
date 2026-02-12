"""
CandleStickBarService - Simplified

Fetches candles from PostgreSQL (candles_5min, candles_15min) with full indicator support:
- OHLCV + VWAP with bands
- EMAs (8, 20, 39, 50) with slopes
- ATR (intraday)
- RVOL metrics (slot-based, cumulative, intraday)
- Slot index for time-of-day analysis

First hour 1-min bars: Real-time only with VWAP and RVOL (no EMAs).

Daily context (IB metrics, volatility ratios) is provided by DailyStatsService.
"""

from dataclasses import dataclass, replace
from datetime import datetime, time, timedelta, timezone
from typing import List, Dict, Optional, Tuple
import statistics
import math
from enum import Enum
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytz
import aiohttp
import asyncio
import psycopg2
from psycopg2.extensions import connection as PgConnection

from services.candle_models import Candle, ZigZagSignal, ZigZagState, ZigZagSignalType
from services.daily_stats_service import DailyStatsService, DailyStats
from config.settings import (
    DATABASE_PATH, API_KEY, API_SECRET, BASE_URL,
    LOG_LEVEL, TRADERPOST_URL, TICKERS_FILE
)
from services.zigzag_service import ZigZagIndicator

import logging

logger = logging.getLogger(__name__)


class CandleStickBarService:
    def __init__(self, db_path: str):
        """
        db_path is a Postgres DSN string, e.g.
        'dbname=market_data user=postgres password=xxx host=localhost port=5432'
        """
        self.headers = {
            "APCA-API-KEY-ID": API_KEY,
            "APCA-API-SECRET-KEY": API_SECRET
        }
        self.db_path = db_path
        self._cache = {}  # { (symbol, timeframe): [bars] }
        self.pst_tz = pytz.timezone('US/Pacific')
        self.est_tz = pytz.timezone('US/Eastern')
        self.utc_tz = pytz.UTC

        # Market hours in PST (6:30 AM to 1:00 PM PST)
        self.market_start_pst = time(6, 30)
        self.market_end_pst = time(13, 0)

        # DailyStatsService for daily context
        self.daily_stats_service = DailyStatsService(db_path)

        # IB candle cache: { symbol: {'date': date, 'candle': Candle} }
        self._ib_candle_cache: Dict[str, Dict] = {}

        # First hour RVOL baselines cache: { symbol: {'date': date, 'baselines': Dict} }
        self._first_hour_rvol_cache: Dict[str, Dict] = {}

        # First hour candles cache: { symbol: {'date': date, 'candles': List[Candle]} }
        self._first_hour_candles_cache: Dict[str, Dict] = {}
        self._db_bars_cache: Dict[Tuple[str, str, str], List[Dict]] = {}
        # Add to __init__:
        self._rvol_baselines_cache: Dict[Tuple[str, str, str], Dict[int, Dict[str, float]]] = {}

        # Shared aiohttp session (created lazily) with connection pooling
        self._aiohttp_session: Optional[aiohttp.ClientSession] = None

        # Retry configuration for Alpaca API calls
        self._max_retries = 5
        self._retry_backoff_base = 1.0  # seconds: 1, 2, 4, 8, 16

    # -----------------------------------------------------------------------
    # Shared aiohttp Session with Connection Pooling
    # -----------------------------------------------------------------------

    def _get_aiohttp_session(self) -> aiohttp.ClientSession:
        """
        Get or create a shared aiohttp session with proper connection pooling.
        The default aiohttp connector allows 100 connections total and 10 per host.
        We increase per-host limit to handle concurrent symbol fetches.
        """
        if self._aiohttp_session is None or self._aiohttp_session.closed:
            connector = aiohttp.TCPConnector(
                limit=100,          # total connections
                limit_per_host=30,  # per-host (data.alpaca.markets)
                ttl_dns_cache=300,  # cache DNS for 5 min
                enable_cleanup_closed=True,
            )
            timeout = aiohttp.ClientTimeout(
                total=30,     # 30s total timeout
                connect=10,   # 10s to establish connection
                sock_read=20, # 20s to read response
            )
            self._aiohttp_session = aiohttp.ClientSession(
                headers=self.headers,
                connector=connector,
                timeout=timeout,
            )
        return self._aiohttp_session

    async def close(self):
        """Close the shared aiohttp session. Call on shutdown."""
        if self._aiohttp_session and not self._aiohttp_session.closed:
            await self._aiohttp_session.close()
            self._aiohttp_session = None

    # -----------------------------------------------------------------------
    # Retry Helpers
    # -----------------------------------------------------------------------

    async def _alpaca_get_with_retry(
        self,
        url: str,
        params: Dict,
        context: str = "",
    ) -> Optional[Dict]:
        """
        Make an async GET request to Alpaca with exponential backoff retry.
        Returns parsed JSON dict on success, None on failure.
        """
        session = self._get_aiohttp_session()

        for attempt in range(self._max_retries + 1):
            try:
                async with session.get(url, params=params) as response:
                    if response.status == 200:
                        return await response.json()
                    elif response.status == 429:
                        # Rate limited — always retry
                        wait = self._retry_backoff_base * (2 ** attempt)
                        logger.warning(
                            f"Alpaca 429 rate limit {context} "
                            f"(attempt {attempt + 1}/{self._max_retries + 1}), "
                            f"retrying in {wait:.1f}s"
                        )
                        await asyncio.sleep(wait)
                        continue
                    elif response.status >= 500:
                        # Server error — retry
                        wait = self._retry_backoff_base * (2 ** attempt)
                        logger.warning(
                            f"Alpaca {response.status} {context} "
                            f"(attempt {attempt + 1}/{self._max_retries + 1}), "
                            f"retrying in {wait:.1f}s"
                        )
                        await asyncio.sleep(wait)
                        continue
                    else:
                        # Client error (400, 403, etc.) — don't retry
                        logger.error(f"Alpaca API error {response.status} {context}")
                        return None

            except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                if attempt < self._max_retries:
                    wait = self._retry_backoff_base * (2 ** attempt)
                    logger.warning(
                        f"Alpaca connection error {context} "
                        f"(attempt {attempt + 1}/{self._max_retries + 1}): "
                        f"{type(e).__name__}: {str(e)[:120]}, "
                        f"retrying in {wait:.1f}s"
                    )
                    await asyncio.sleep(wait)
                else:
                    logger.error(
                        f"Alpaca request failed after {self._max_retries + 1} attempts "
                        f"{context}: {e}"
                    )
                    return None

        logger.error(f"Alpaca request exhausted retries {context}")
        return None

    def _alpaca_get_sync_with_retry(
        self,
        url: str,
        params: Dict,
        context: str = "",
    ) -> Optional[Dict]:
        """
        Make a sync GET request to Alpaca with exponential backoff retry.
        For use in non-async methods (e.g. IB candle recovery).
        Returns parsed JSON dict on success, None on failure.
        """
        import requests
        import time as time_mod

        for attempt in range(self._max_retries + 1):
            try:
                response = requests.get(
                    url,
                    headers=self.headers,
                    params=params,
                    timeout=30,
                )
                if response.status_code == 200:
                    return response.json()
                elif response.status_code == 429 or response.status_code >= 500:
                    wait = self._retry_backoff_base * (2 ** attempt)
                    logger.warning(
                        f"Alpaca {response.status_code} {context} "
                        f"(attempt {attempt + 1}/{self._max_retries + 1}), "
                        f"retrying in {wait:.1f}s"
                    )
                    time_mod.sleep(wait)
                    continue
                else:
                    logger.error(f"Alpaca API error {response.status_code} {context}")
                    return None

            except (requests.ConnectionError, requests.Timeout) as e:
                if attempt < self._max_retries:
                    wait = self._retry_backoff_base * (2 ** attempt)
                    logger.warning(
                        f"Alpaca connection error {context} "
                        f"(attempt {attempt + 1}/{self._max_retries + 1}): "
                        f"{type(e).__name__}: {str(e)[:120]}, "
                        f"retrying in {wait:.1f}s"
                    )
                    time_mod.sleep(wait)
                else:
                    logger.error(
                        f"Alpaca request failed after {self._max_retries + 1} attempts "
                        f"{context}: {e}"
                    )
                    return None

        logger.error(f"Alpaca request exhausted retries {context}")
        return None

    # -----------------------------------------------------------------------
    # Connection & Market Hours
    # -----------------------------------------------------------------------

    def _get_connection(self) -> PgConnection:
        """Get a PostgreSQL connection."""
        return psycopg2.connect(self.db_path)

    def _normalize_timestamp(self, ts: datetime) -> datetime:
        """
        Normalize timestamp to consistent UTC format using pytz.UTC.
        Handles: naive timestamps, pandas UTC, Python timezone.utc, +00:00 offset.
        """
        if ts.tzinfo is None:
            # Assume naive timestamps are UTC
            return self.utc_tz.localize(ts)

        # Convert to pytz UTC for consistency
        return ts.astimezone(self.utc_tz)

    def is_market_hours(self) -> bool:
        """Check if current time is within market hours (6:30 AM to 1:00 PM PST)."""
        now_pst = datetime.now(self.pst_tz).time()

        if datetime.now(self.pst_tz).weekday() >= 5:
            return False

        return self.market_start_pst <= now_pst <= self.market_end_pst

    def is_first_hour(self) -> bool:
        """Check if current time is within first hour (9:30 AM - 10:30 AM ET)."""
        now_et = datetime.now(self.est_tz)

        if now_et.weekday() >= 5:
            return False

        current_time = now_et.time()
        return time(9, 30) <= current_time < time(10, 30)

    def is_ib_complete(self) -> bool:
        """Check if IB period (first 15 min) is complete."""
        now_et = datetime.now(self.est_tz)
        return now_et.time() >= time(9, 45)

    def is_bar_in_market_hours(self, timestamp: datetime) -> bool:
        """Check if a bar timestamp is within market hours."""
        # Normalize to UTC first, then convert to PST
        ts_utc = self._normalize_timestamp(timestamp)
        pst_time = ts_utc.astimezone(self.pst_tz)
        bar_time = pst_time.time()

        if pst_time.weekday() >= 5:
            return False

        return self.market_start_pst <= bar_time <= self.market_end_pst

    # -----------------------------------------------------------------------
    # Slot Index Computation
    # -----------------------------------------------------------------------

    def _compute_slot_index(self, timestamp: datetime, interval_minutes: int = 15) -> Optional[int]:
        """Compute slot_index from timestamp (0-based from market open)."""
        if timestamp.tzinfo is None:
            ts_utc = self.utc_tz.localize(timestamp)
        else:
            ts_utc = timestamp

        ts_et = ts_utc.astimezone(self.est_tz)
        total_min = ts_et.hour * 60 + ts_et.minute
        start, end = 9 * 60 + 30, 16 * 60  # 9:30 AM to 4:00 PM ET

        if total_min < start or total_min >= end:
            return None

        return int((total_min - start) // interval_minutes)

    def _compute_first_hour_slot_index(self, timestamp: datetime) -> Optional[int]:
        """
        Compute slot_index for first hour 1-min bars (0-59).
        Slot 0 = 9:30 AM ET, Slot 59 = 10:29 AM ET
        """
        if timestamp.tzinfo is None:
            ts_utc = self.utc_tz.localize(timestamp)
        else:
            ts_utc = timestamp

        ts_et = ts_utc.astimezone(self.est_tz)
        total_min = ts_et.hour * 60 + ts_et.minute

        start_min = 9 * 60 + 30  # 570
        end_min = 10 * 60 + 30   # 630

        if total_min < start_min or total_min >= end_min:
            return None

        return total_min - start_min

    # -----------------------------------------------------------------------
    # RVOL Baselines
    # -----------------------------------------------------------------------

    def get_rvol_baselines(self, symbol: str, timeframe: str = "15min") -> Dict[int, Dict[str, float]]:
        """
        Fetch RVOL baselines per slot from DB for 5min/15min bars.
        Includes pct_of_day_typical for intraday RVOL projection.
        """
        today = datetime.now(self.est_tz).strftime("%Y-%m-%d")
        cache_key = (symbol.upper(), timeframe, today)

        if cache_key in self._rvol_baselines_cache:
            return self._rvol_baselines_cache[cache_key]

        table_name = f"candles_{timeframe}"
        baselines: Dict[int, Dict[str, float]] = {}

        try:
            conn = self._get_connection()
            cursor = conn.cursor()

            query = f"""
                SELECT DISTINCT ON (slot_index)
                    slot_index,
                    rvol_slot_baseline_20,
                    rvol_cum_baseline_20,
                    pct_of_day_typical,
                    avg_daily_volume_20
                FROM {table_name}
                WHERE symbol = %s 
                    AND slot_index IS NOT NULL
                    AND rvol_slot_baseline_20 IS NOT NULL
                ORDER BY slot_index, timestamp DESC
            """
            cursor.execute(query, (symbol.upper(),))
            rows = cursor.fetchall()

            for row in rows:
                slot_idx = int(row[0])
                baselines[slot_idx] = {
                    'slot_baseline': float(row[1]) if row[1] else 0.0,
                    'cum_baseline': float(row[2]) if row[2] else 0.0,
                    'pct_of_day_typical': float(row[3]) if row[3] else 0.0,
                    'avg_daily_volume_20': float(row[4]) if row[4] else 0.0,
                }

            cursor.close()
            conn.close()

            self._rvol_baselines_cache[cache_key] = baselines
            return baselines

        except Exception as e:
            print(f"Error fetching RVOL baselines for {symbol}: {e}")
            return {}

    def get_first_hour_rvol_baselines(self, symbol: str) -> Dict[int, Dict[str, float]]:
        """
        Fetch RVOL baselines per 1-min slot from candles_1min_first_hour.
        Caches per symbol per day.
        """
        today = datetime.now(self.est_tz).date()
        cache_key = symbol.upper()

        # Check cache
        if cache_key in self._first_hour_rvol_cache:
            cached = self._first_hour_rvol_cache[cache_key]
            if cached['date'] == today:
                return cached['baselines']

        baselines: Dict[int, Dict[str, float]] = {}

        try:
            conn = self._get_connection()
            cursor = conn.cursor()

            query = """
                SELECT DISTINCT ON (slot_index)
                    slot_index,
                    rvol_slot_baseline_20,
                    rvol_cum_baseline_20
                FROM candles_1min_first_hour
                WHERE symbol = %s 
                    AND slot_index IS NOT NULL
                    AND rvol_slot_baseline_20 IS NOT NULL
                ORDER BY slot_index, timestamp DESC
            """
            cursor.execute(query, (symbol.upper(),))
            rows = cursor.fetchall()

            for row in rows:
                slot_idx = int(row[0])
                baselines[slot_idx] = {
                    'slot_baseline': float(row[1]) if row[1] else 0.0,
                    'cum_baseline': float(row[2]) if row[2] else 0.0,
                }

            cursor.close()
            conn.close()

            # Cache it
            self._first_hour_rvol_cache[cache_key] = {
                'date': today,
                'baselines': baselines
            }

            return baselines

        except Exception as e:
            print(f"Error fetching first hour RVOL baselines for {symbol}: {e}")
            return {}

    # -----------------------------------------------------------------------
    # IB Candle Cache
    # -----------------------------------------------------------------------

    def get_ib_candle(self, symbol: str) -> Optional[Candle]:
        """
        Get cached IB candle for symbol (today only).
        If not in cache but IB is complete, attempts recovery from API.
        Returns Candle object with all indicators.
        """
        today = datetime.now(self.est_tz).date()
        cache_key = symbol.upper()

        # Check cache first
        if cache_key in self._ib_candle_cache and self._ib_candle_cache[cache_key]['date'] == today:
            return self._ib_candle_cache[cache_key]['candle']

        return None

    async def _recover_ib_candle_from_api_async(self, symbol: str) -> Optional[Candle]:
        """
        Async version: Recover IB candle from Alpaca API.
        Fetches today's 15-min bars and extracts slot_index=0.
        """
        today = datetime.now(self.est_tz).date()
        cache_key = symbol.upper()

        try:
            url = f"https://data.alpaca.markets/v2/stocks/{symbol}/bars"

            start_dt = datetime.combine(today, time(9, 30)).replace(tzinfo=self.est_tz)
            end_dt = datetime.now(self.est_tz)

            params = {
                "timeframe": "15Min",
                "start": start_dt.isoformat(),
                "end": end_dt.isoformat(),
                "limit": 5,
                "adjustment": "split",
                "feed": "sip"
            }

            data = await self._alpaca_get_with_retry(
                url, params, context=f"IB candle recovery {symbol}"
            )

            if data is None:
                return None

            bars = data.get('bars', [])
            if not bars:
                logger.info(f"No bars returned for {symbol} IB recovery")
                return None

            bar = bars[0]
            bar_time = datetime.fromisoformat(bar['t'].replace('Z', '+00:00'))
            bar_time = self._normalize_timestamp(bar_time)

            candle = Candle(
                timestamp=bar_time,
                open=float(bar['o']),
                high=float(bar['h']),
                low=float(bar['l']),
                close=float(bar['c']),
                volume=int(bar['v']),
                vwap=float(bar.get('vw', 0)),
                vwap_upper=0.0,
                vwap_lower=0.0,
                slot_index=0,
            )

            self._ib_candle_cache[cache_key] = {
                'date': today,
                'candle': candle
            }

            logger.info(f"Recovered IB candle for {symbol} from API")
            return candle

        except Exception as e:
            logger.error(f"Error recovering IB candle for {symbol} from API: {e}")
            return None

    def _recover_ib_candle_from_api(self, symbol: str) -> Optional[Candle]:
        """
        Sync version: Recover IB candle from Alpaca API.
        Uses synchronous requests with retry for use in non-async context.
        """
        today = datetime.now(self.est_tz).date()
        cache_key = symbol.upper()

        try:
            url = f"https://data.alpaca.markets/v2/stocks/{symbol}/bars"

            start_dt = datetime.combine(today, time(9, 30)).replace(tzinfo=self.est_tz)
            end_dt = datetime.now(self.est_tz)

            params = {
                "timeframe": "15Min",
                "start": start_dt.isoformat(),
                "end": end_dt.isoformat(),
                "limit": 5,
                "adjustment": "split",
                "feed": "sip"
            }

            data = self._alpaca_get_sync_with_retry(
                url, params, context=f"IB candle recovery (sync) {symbol}"
            )

            if data is None:
                return None

            bars = data.get('bars', [])
            if not bars:
                logger.info(f"No bars returned for {symbol} IB recovery")
                return None

            bar = bars[0]
            bar_time = datetime.fromisoformat(bar['t'].replace('Z', '+00:00'))
            bar_time = self._normalize_timestamp(bar_time)

            candle = Candle(
                timestamp=bar_time,
                open=float(bar['o']),
                high=float(bar['h']),
                low=float(bar['l']),
                close=float(bar['c']),
                volume=int(bar['v']),
                vwap=float(bar.get('vw', 0)),
                vwap_upper=0.0,
                vwap_lower=0.0,
                slot_index=0,
            )

            self._ib_candle_cache[cache_key] = {
                'date': today,
                'candle': candle
            }

            logger.info(f"Recovered IB candle for {symbol} from API")
            return candle

        except Exception as e:
            logger.error(f"Error recovering IB candle for {symbol} from API: {e}")
            return None

    def recover_session_caches(self, symbols: List[str]) -> Dict[str, bool]:
        """
        Recover caches for multiple symbols after restart.
        Call this on startup with ETF tickers.

        Returns dict of symbol -> success status.
        """
        results = {}

        if not self.is_ib_complete():
            print("IB not complete yet, skipping cache recovery")
            return results

        for symbol in symbols:
            try:
                ib_candle = self._recover_ib_candle_from_api(symbol)
                results[symbol] = ib_candle is not None
            except Exception as e:
                print(f"Error recovering caches for {symbol}: {e}")
                results[symbol] = False

        recovered_count = sum(1 for v in results.values() if v)
        print(f"Recovered IB candles for {recovered_count}/{len(symbols)} symbols from API")

        return results

    # -----------------------------------------------------------------------
    # Database Bars (5min / 15min)
    # -----------------------------------------------------------------------

    def get_database_bars(self, symbol: str, timeframe: str = "15min", limit: int = 100, force_refresh: bool = False) -> List[Dict]:
        """
        Fetch bars from Postgres with ALL indicator values.
        Caches results per symbol/timeframe/date.
        """
        today = datetime.now(self.est_tz).strftime("%Y-%m-%d")
        cache_key = (symbol.upper(), timeframe, today)

        # Return cached if available and not forcing refresh
        if not force_refresh and cache_key in self._db_bars_cache:
            cached = self._db_bars_cache[cache_key]
            # Return last `limit` bars from cache
            return cached[-limit:] if len(cached) > limit else cached

        table_name = f"candles_{timeframe}"

        try:
            conn = self._get_connection()
            cursor = conn.cursor()

            # Fetch more than limit to maximize cache utility
            fetch_limit = max(limit, 200)

            query = f"""
                SELECT 
                    timestamp, open, high, low, close, volume, vwap,
                    ema_8, ema_20, ema_39, ema_50,
                    ema_39_slope, ema_50_slope,
                    atr,
                    slot_index, cum_volume,
                    rvol_slot_20, rvol_slot_baseline_20,
                    rvol_cum_20, rvol_cum_baseline_20,
                    intraday_rvol_20, avg_daily_volume_20, pct_of_day_typical
                FROM {table_name}
                WHERE symbol = %s
                ORDER BY timestamp DESC
                LIMIT %s
            """
            cursor.execute(query, (symbol.upper(), fetch_limit))
            rows = cursor.fetchall()

            bars: List[Dict] = []
            for row in rows:
                ts = pd.to_datetime(row[0], utc=True).to_pydatetime()
                ts = self._normalize_timestamp(ts)
                bars.append({
                    'timestamp': ts,
                    'open': float(row[1]),
                    'high': float(row[2]),
                    'low': float(row[3]),
                    'close': float(row[4]),
                    'volume': int(row[5]),
                    'vwap': float(row[6]) if row[6] is not None else None,
                    'ema8': float(row[7]) if row[7] is not None else None,
                    'ema20': float(row[8]) if row[8] is not None else None,
                    'ema39': float(row[9]) if row[9] is not None else None,
                    'ema50': float(row[10]) if row[10] is not None else None,
                    'ema39_slope': float(row[11]) if row[11] is not None else None,
                    'ema50_slope': float(row[12]) if row[12] is not None else None,
                    'atr': float(row[13]) if row[13] is not None else None,
                    'slot_index': int(row[14]) if row[14] is not None else None,
                    'cum_volume': int(row[15]) if row[15] is not None else None,
                    'rvol_slot_20': float(row[16]) if row[16] is not None else None,
                    'rvol_slot_baseline_20': float(row[17]) if row[17] is not None else None,
                    'rvol_cum_20': float(row[18]) if row[18] is not None else None,
                    'rvol_cum_baseline_20': float(row[19]) if row[19] is not None else None,
                    'intraday_rvol_20': float(row[20]) if row[20] is not None else None,
                    'avg_daily_volume_20': float(row[21]) if row[21] is not None else None,
                    'pct_of_day_typical': float(row[22]) if row[22] is not None else None,
                })

            cursor.close()
            conn.close()

            bars.reverse()

            # Cache full result
            self._db_bars_cache[cache_key] = bars

            return bars[-limit:] if len(bars) > limit else bars

        except psycopg2.Error as e:
            print(f"Database error fetching {symbol} bars: {e}")
            return []
        except Exception as e:
            print(f"Error fetching database bars for {symbol}: {e}")
            return []

    def clear_db_bars_cache(self, symbol: str = None, timeframe: str = None):
        """Clear DB bars cache. Optionally filter by symbol/timeframe."""
        if symbol is None and timeframe is None:
            self._db_bars_cache.clear()
        else:
            keys_to_remove = [
                k for k in self._db_bars_cache
                if (symbol is None or k[0] == symbol.upper()) and
                   (timeframe is None or k[1] == timeframe)
            ]
            for k in keys_to_remove:
                del self._db_bars_cache[k]

    # -----------------------------------------------------------------------
    # Slope Calculation
    # -----------------------------------------------------------------------

    def _calculate_slope(self, values: List[float], lookback: int = 5) -> float:
        """Calculate slope using linear regression over the last N values."""
        if len(values) < 2:
            return 0.0

        window = values[-lookback:] if len(values) >= lookback else values
        n = len(window)

        if n < 2:
            return 0.0

        x_values = list(range(n))
        y_values = window

        x_mean = sum(x_values) / n
        y_mean = sum(y_values) / n

        numerator = sum((x_values[j] - x_mean) * (y_values[j] - y_mean) for j in range(n))
        denominator = sum((x_values[j] - x_mean) ** 2 for j in range(n))

        if denominator == 0:
            return 0.0

        return round(numerator / denominator, 6)

    # -----------------------------------------------------------------------
    # Real-time Bars (5min / 15min)
    # -----------------------------------------------------------------------

    async def get_realtime_bars(
        self,
        symbol: str,
        timeframe: str,
        last_ema8: float,
        last_ema20: float,
        last_ema39: float,
        last_ema50: float = 0.0,
        last_atr: float = 0.0,
        atr_period: int = 14,
        ema39_history_seed: Optional[List[float]] = None,
        ema50_history_seed: Optional[List[float]] = None,
        rvol_baselines: Optional[Dict[int, Dict[str, float]]] = None,
        avg_daily_volume: float = 0.0,
        load_history: bool = False
    ) -> List[Dict]:
        """
        Fetch real-time bars from Alpaca API and calculate indicators incrementally.
        Also caches IB candle once complete.
        """
        url = f"{BASE_URL}/stocks/bars"
        today = datetime.now(self.pst_tz).date()
        if load_history:
            today -= timedelta(days=5)
        dt_pst = self.pst_tz.localize(datetime.combine(today, time(6, 30)))
        dt_utc = dt_pst.astimezone(self.utc_tz)

        params = {
            'symbols': symbol,
            'timeframe': timeframe,
            'start': dt_utc.isoformat(),
            'end': datetime.now(self.utc_tz).isoformat(),
            'adjustment': 'split',
            'sort': 'asc'
        }

        try:
            data = await self._alpaca_get_with_retry(
                url, params, context=f"realtime bars {symbol} {timeframe}"
            )

            if data is None:
                return []

            bars: List[Dict] = []
            current_time_utc = datetime.now(self.utc_tz)

            if symbol not in data.get('bars', {}):
                return []

            raw_bars: List[Dict] = []
            timeframe_minutes = int(timeframe.replace('Min', '').replace('min', ''))

            for bar in data['bars'][symbol]:
                utc_time = datetime.fromisoformat(bar['t'].replace('Z', '+00:00'))
                # Normalize to pytz UTC for consistency
                utc_time = self._normalize_timestamp(utc_time)

                time_diff_seconds = (current_time_utc - utc_time).total_seconds()
                if time_diff_seconds < timeframe_minutes * 60 - 0.1:
                    continue

                raw_bars.append({
                    'timestamp': utc_time,
                    'open': float(bar['o']),
                    'high': float(bar['h']),
                    'low': float(bar['l']),
                    'close': float(bar['c']),
                    'volume': int(bar['v'])
                })

            raw_bars.sort(key=lambda x: x['timestamp'])

            # Initialize accumulators
            cumulative_pv = 0
            cumulative_volume = 0
            vwap_data: List[Tuple[float, int]] = []

            current_ema8 = last_ema8 if last_ema8 else None
            current_ema20 = last_ema20 if last_ema20 else None
            current_ema39 = last_ema39 if last_ema39 else None
            current_ema50 = last_ema50 if last_ema50 else None
            current_atr = last_atr if last_atr else None

            vwap_history: List[float] = []
            ema39_history: List[float] = list(ema39_history_seed) if ema39_history_seed else []
            ema50_history: List[float] = list(ema50_history_seed) if ema50_history_seed else []

            prev_close = None
            ema_slope_lookback = 5

            alpha_8 = 2 / (8 + 1)
            alpha_20 = 2 / (20 + 1)
            alpha_39 = 2 / (39 + 1)
            alpha_50 = 2 / (50 + 1)
            alpha_atr = 1 / atr_period

            for bar in raw_bars:
                typical_price = (bar['high'] + bar['low'] + bar['close']) / 3

                cumulative_pv += typical_price * bar['volume']
                cumulative_volume += bar['volume']
                vwap_data.append((typical_price, bar['volume']))

                vwap = round(cumulative_pv / cumulative_volume, 2) if cumulative_volume > 0 else 0.00

                sum_squared_deviations = sum((p - vwap) ** 2 * v for p, v in vwap_data)
                variance = sum_squared_deviations / cumulative_volume if cumulative_volume > 0 else 0
                std_dev = variance ** 0.5

                bar['vwap'] = vwap
                bar['vwap_upper'] = round(vwap + std_dev, 2)
                bar['vwap_lower'] = round(vwap - std_dev, 2)

                vwap_history.append(vwap)
                bar['vwap_slope'] = self._calculate_slope(vwap_history, len(vwap_history))

                close_price = bar['close']

                # EMAs
                if current_ema8 is not None:
                    current_ema8 = round((close_price * alpha_8) + (current_ema8 * (1 - alpha_8)), 3)
                else:
                    current_ema8 = close_price

                if current_ema20 is not None:
                    current_ema20 = round((close_price * alpha_20) + (current_ema20 * (1 - alpha_20)), 3)
                else:
                    current_ema20 = close_price

                if current_ema39 is not None:
                    current_ema39 = round((close_price * alpha_39) + (current_ema39 * (1 - alpha_39)), 3)
                else:
                    current_ema39 = close_price

                if current_ema50 is not None:
                    current_ema50 = round((close_price * alpha_50) + (current_ema50 * (1 - alpha_50)), 3)
                else:
                    current_ema50 = close_price

                bar['ema8'] = current_ema8
                bar['ema20'] = current_ema20
                bar['ema39'] = current_ema39
                bar['ema50'] = current_ema50

                ema39_history.append(current_ema39)
                ema50_history.append(current_ema50)

                bar['ema39_slope'] = self._calculate_slope(ema39_history, ema_slope_lookback)
                bar['ema50_slope'] = self._calculate_slope(ema50_history, ema_slope_lookback)

                # ATR
                if prev_close is not None:
                    true_range = max(
                        bar['high'] - bar['low'],
                        abs(bar['high'] - prev_close),
                        abs(bar['low'] - prev_close)
                    )
                else:
                    true_range = bar['high'] - bar['low']

                if current_atr is not None:
                    current_atr = round(current_atr + alpha_atr * (true_range - current_atr), 4)
                else:
                    current_atr = round(true_range, 4)

                bar['atr'] = current_atr
                prev_close = bar['close']

                # RVOL
                slot_idx = self._compute_slot_index(bar['timestamp'], timeframe_minutes)
                bar['slot_index'] = slot_idx
                bar['cum_volume'] = cumulative_volume

                if rvol_baselines and slot_idx is not None and slot_idx in rvol_baselines:
                    baseline = rvol_baselines[slot_idx]
                    slot_baseline = baseline.get('slot_baseline', 0)
                    cum_baseline = baseline.get('cum_baseline', 0)
                    pct_of_day = baseline.get('pct_of_day_typical', 0)
                    baseline_avg_daily_vol = baseline.get('avg_daily_volume_20', 0)

                    bar['rvol_slot_20'] = round(bar['volume'] / slot_baseline, 4) if slot_baseline > 0 else None
                    bar['rvol_slot_baseline_20'] = slot_baseline
                    bar['rvol_cum_20'] = round(cumulative_volume / cum_baseline, 4) if cum_baseline > 0 else None
                    bar['rvol_cum_baseline_20'] = cum_baseline

                    # pct_of_day_typical comes from baseline (historical median % of daily volume at this slot)
                    bar['pct_of_day_typical'] = pct_of_day if pct_of_day > 0 else None

                    # Use baseline avg_daily_volume if available, else use passed-in value
                    effective_avg_daily_vol = baseline_avg_daily_vol if baseline_avg_daily_vol > 0 else avg_daily_volume
                    bar['avg_daily_volume_20'] = effective_avg_daily_vol if effective_avg_daily_vol > 0 else None

                    # intraday_rvol_20: project cumulative to EOD, then compare to avg daily volume
                    # projected_eod = cum_volume / pct_of_day_typical
                    # intraday_rvol = projected_eod / avg_daily_volume
                    if pct_of_day > 0 and effective_avg_daily_vol > 0:
                        projected_eod = cumulative_volume / pct_of_day
                        bar['intraday_rvol_20'] = round(projected_eod / effective_avg_daily_vol, 4)
                    else:
                        bar['intraday_rvol_20'] = None
                else:
                    bar['rvol_slot_20'] = None
                    bar['rvol_slot_baseline_20'] = None
                    bar['rvol_cum_20'] = None
                    bar['rvol_cum_baseline_20'] = None
                    bar['pct_of_day_typical'] = None
                    bar['intraday_rvol_20'] = None
                    bar['avg_daily_volume_20'] = avg_daily_volume if avg_daily_volume > 0 else None

                bars.append(bar)

            return bars

        except Exception as e:
            logger.error(f"Exception fetching bars for {symbol}: {e}")
            return []

    # -----------------------------------------------------------------------
    # Bar to Candle Conversion
    # -----------------------------------------------------------------------

    def _bar_to_candle(self, bar: Dict, timeframe: int) -> Candle:
        """Convert a bar dictionary to a Candle object with all fields mapped."""
        return Candle(
            timestamp=bar['timestamp'],
            open=bar['open'],
            high=bar['high'],
            low=bar['low'],
            close=bar['close'],
            volume=bar['volume'],
            timeframe=timeframe,
            vwap=bar.get('vwap'),
            vwap_upper=bar.get('vwap_upper'),
            vwap_lower=bar.get('vwap_lower'),
            vwap_slope=bar.get('vwap_slope'),
            ema8=bar.get('ema8'),
            ema20=bar.get('ema20'),
            ema39=bar.get('ema39'),
            ema50=bar.get('ema50'),
            ema39_slope=bar.get('ema39_slope'),
            ema50_slope=bar.get('ema50_slope'),
            atr=bar.get('atr'),
            slot_index=bar.get('slot_index'),
            cum_volume=bar.get('cum_volume'),
            rvol_slot_20=bar.get('rvol_slot_20'),
            rvol_slot_baseline_20=bar.get('rvol_slot_baseline_20'),
            rvol_cum_20=bar.get('rvol_cum_20'),
            rvol_cum_baseline_20=bar.get('rvol_cum_baseline_20'),
            intraday_rvol_20=bar.get('intraday_rvol_20'),
            avg_daily_volume_20=bar.get('avg_daily_volume_20'),
            pct_of_day_typical=bar.get('pct_of_day_typical'),
        )

    # -----------------------------------------------------------------------
    # Combined Bars (5min / 15min)
    # -----------------------------------------------------------------------

    async def get_combined_bars(
        self,
        symbol: str,
        daily_context: DailyStats,
        timeframe: str = "15min",
        limit: int = 100
    ) -> List[Candle]:
        """
        Get combined bars from database and real-time data.
        During market hours: database + real-time data
        After hours: database data only
        """
        db_bars = self.get_database_bars(symbol, timeframe, limit)
        candles: List[Candle] = []

        tf_minutes = 5 if timeframe == "5min" else 15
        atr_period = 12 if timeframe == "5min" else 8
        slope_lookback = 5

        if self.is_market_hours():
            latest_db_timestamp = None
            latest_bar_ema8 = None
            latest_bar_ema20 = None
            latest_bar_ema39 = None
            latest_bar_ema50 = None
            latest_bar_atr = None

            ema39_history_seed: List[float] = []
            ema50_history_seed: List[float] = []

            if db_bars:
                latest_db_timestamp = db_bars[-1]['timestamp']
                latest_bar_ema8 = db_bars[-1].get('ema8')
                latest_bar_ema20 = db_bars[-1].get('ema20')
                latest_bar_ema39 = db_bars[-1].get('ema39')
                latest_bar_ema50 = db_bars[-1].get('ema50')
                latest_bar_atr = db_bars[-1].get('atr')

                recent_bars = db_bars[-slope_lookback:] if len(db_bars) >= slope_lookback else db_bars
                ema39_history_seed = [b.get('ema39') for b in recent_bars if b.get('ema39') is not None]
                ema50_history_seed = [b.get('ema50') for b in recent_bars if b.get('ema50') is not None]

            rvol_baselines = self.get_rvol_baselines(symbol, timeframe)
            avg_daily_volume = daily_context.avg_daily_volume_20 if daily_context and daily_context.avg_daily_volume_20 else 0.0

            load_history = len(db_bars) == 0
            rt_timeframe = timeframe.replace("min", "Min")

            realtime_bars = await self.get_realtime_bars(
                symbol,
                rt_timeframe,
                latest_bar_ema8 or 0.0,
                latest_bar_ema20 or 0.0,
                latest_bar_ema39 or 0.0,
                latest_bar_ema50 or 0.0,
                latest_bar_atr or 0.0,
                atr_period=atr_period,
                ema39_history_seed=ema39_history_seed,
                ema50_history_seed=ema50_history_seed,
                rvol_baselines=rvol_baselines,
                avg_daily_volume=avg_daily_volume,
                load_history=load_history
            )

            # Cache IB candle from first 15-min bar if not already cached
            if timeframe == "15min" and realtime_bars and self.get_ib_candle(symbol) is None:
                ib_bar = next((b for b in realtime_bars if b.get('slot_index') == 0), None)
                if ib_bar and self.is_ib_complete():
                    today = datetime.now(self.est_tz).date()
                    self._ib_candle_cache[symbol.upper()] = {
                        'date': today,
                        'candle': self._bar_to_candle(ib_bar, 15)
                    }

            combined_bars = db_bars.copy()

            for rt_bar in realtime_bars:
                if not latest_db_timestamp or rt_bar['timestamp'] > latest_db_timestamp:
                    if not any(bar['timestamp'] == rt_bar['timestamp'] for bar in combined_bars):
                        combined_bars.append(rt_bar)

            combined_bars.sort(key=lambda x: x['timestamp'])

            if len(combined_bars) > limit:
                combined_bars = combined_bars[-limit:]

            for bar in combined_bars:
                candles.append(self._bar_to_candle(bar, tf_minutes))
        else:
            for bar in db_bars:
                candles.append(self._bar_to_candle(bar, tf_minutes))

        zInd = ZigZagIndicator()
        zInd.calculate(symbol, candles)

        atr_indicator = ATRIndicator(period=atr_period)
        for i, c in enumerate(candles):
            prev_c = candles[i - 1] if i > 0 else None
            c.atr = atr_indicator.add_candle(c, prev_c)

        return candles

    async def get_combined_bars_with_context(
        self,
        symbol: str,
        timeframe: str = "15min",
        limit: int = 100
    ) -> Tuple[List[Candle], Optional[DailyStats]]:
        """Get combined bars along with daily bar context."""
        daily_context = self.daily_stats_service.get_daily_stats(symbol)
        candles = await self.get_combined_bars(symbol, daily_context, timeframe, limit)
        return candles, daily_context

    # -----------------------------------------------------------------------
    # First Hour 1-Min Bars (Real-time Only)
    # -----------------------------------------------------------------------

    def _first_hour_bar_to_candle(self, bar: Dict) -> Candle:
        """Convert a first hour bar dict to a Candle object."""
        return Candle(
            timestamp=bar['timestamp'],
            open=bar['open'],
            high=bar['high'],
            low=bar['low'],
            close=bar['close'],
            volume=bar['volume'],
            timeframe=1,  # 1-minute
            vwap=bar.get('vwap'),
            vwap_upper=bar.get('vwap_upper'),
            vwap_lower=bar.get('vwap_lower'),
            slot_index=bar.get('slot_index'),
            cum_volume=bar.get('cum_volume'),
            rvol_slot_20=bar.get('rvol_slot_20'),
            rvol_slot_baseline_20=bar.get('rvol_slot_baseline_20'),
            rvol_cum_20=bar.get('rvol_cum_20'),
            rvol_cum_baseline_20=bar.get('rvol_cum_baseline_20'),
        )

    def get_cached_first_hour_candles(self, symbol: str) -> Optional[List[Candle]]:
        """
        Get cached first hour candles for symbol (today only).
        Returns cached candles if first hour has ended, None otherwise.
        """
        today = datetime.now(self.est_tz).date()
        cache_key = symbol.upper()

        if cache_key in self._first_hour_candles_cache:
            cached = self._first_hour_candles_cache[cache_key]
            if cached['date'] == today:
                return cached['candles']

        return None

    def _cache_first_hour_candles(self, symbol: str, candles: List[Candle]) -> None:
        """Cache first hour candles for a symbol."""
        today = datetime.now(self.est_tz).date()
        cache_key = symbol.upper()

        # Only cache if we have meaningful data (at least 30 candles = half of first hour)
        if len(candles) >= 30:
            self._first_hour_candles_cache[cache_key] = {
                'date': today,
                'candles': candles.copy()
            }

    async def get_first_hour_bars(self, symbol: str) -> List[Candle]:
        """
        Fetch real-time 1-min bars for first hour.
        Calculates: VWAP with bands, RVOL (using DB baselines)
        No EMAs - not needed for 1-min.

        During first hour: fetches real-time and caches when near end.
        After first hour: returns cached candles, or fetches from API if cache missing.

        Returns List[Candle].
        """
        # After first hour, try cache first
        if not self.is_first_hour():
            cached = self.get_cached_first_hour_candles(symbol)
            if cached:
                return cached
            # Cache miss after first hour - try to recover from API
            # API still has today's data, we just filter to first hour bars

        # Fetch RVOL baselines from DB (cached)
        rvol_baselines = self.get_first_hour_rvol_baselines(symbol)

        url = f"{BASE_URL}/stocks/bars"
        today = datetime.now(self.pst_tz).date()
        dt_pst = self.pst_tz.localize(datetime.combine(today, time(6, 30)))
        dt_utc = dt_pst.astimezone(self.utc_tz)

        params = {
            'symbols': symbol,
            'timeframe': '1Min',
            'start': dt_utc.isoformat(),
            'end': datetime.now(self.utc_tz).isoformat(),
            'adjustment': 'split',
            'sort': 'asc'
        }

        try:
            data = await self._alpaca_get_with_retry(
                url, params, context=f"first hour bars {symbol}"
            )

            if data is None:
                return []

            candles: List[Candle] = []
            current_time_utc = datetime.now(self.utc_tz)

            if symbol not in data.get('bars', {}):
                return []

            # Accumulators
            cumulative_pv = 0.0
            cumulative_volume = 0
            vwap_data: List[Tuple[float, int]] = []

            for bar in data['bars'][symbol]:
                utc_time = datetime.fromisoformat(bar['t'].replace('Z', '+00:00'))
                # Normalize to pytz UTC for consistency
                utc_time = self._normalize_timestamp(utc_time)

                # Skip incomplete bars
                if (current_time_utc - utc_time).total_seconds() < 59.9:
                    continue

                # Only first hour (slot 0-59)
                slot_idx = self._compute_first_hour_slot_index(utc_time)
                if slot_idx is None:
                    continue

                volume = int(bar['v'])
                high = float(bar['h'])
                low = float(bar['l'])
                close = float(bar['c'])
                typical_price = (high + low + close) / 3

                # VWAP
                cumulative_pv += typical_price * volume
                cumulative_volume += volume
                vwap_data.append((typical_price, volume))
                vwap = round(cumulative_pv / cumulative_volume, 2) if cumulative_volume > 0 else 0.0

                # VWAP bands
                sum_sq_dev = sum((p - vwap) ** 2 * v for p, v in vwap_data)
                std_dev = (sum_sq_dev / cumulative_volume) ** 0.5 if cumulative_volume > 0 else 0.0

                # RVOL from baselines
                rvol_slot = None
                rvol_cum = None
                slot_baseline = None
                cum_baseline = None

                if rvol_baselines and slot_idx in rvol_baselines:
                    baseline = rvol_baselines[slot_idx]
                    slot_baseline = baseline.get('slot_baseline', 0)
                    cum_baseline = baseline.get('cum_baseline', 0)

                    if slot_baseline > 0:
                        rvol_slot = round(volume / slot_baseline, 4)
                    if cum_baseline > 0:
                        rvol_cum = round(cumulative_volume / cum_baseline, 4)

                bar_dict = {
                    'timestamp': utc_time,
                    'open': float(bar['o']),
                    'high': high,
                    'low': low,
                    'close': close,
                    'volume': volume,
                    'vwap': vwap,
                    'vwap_upper': round(vwap + std_dev, 2),
                    'vwap_lower': round(vwap - std_dev, 2),
                    'slot_index': slot_idx,
                    'cum_volume': cumulative_volume,
                    'rvol_slot_20': rvol_slot,
                    'rvol_slot_baseline_20': slot_baseline,
                    'rvol_cum_20': rvol_cum,
                    'rvol_cum_baseline_20': cum_baseline,
                }

                candles.append(self._first_hour_bar_to_candle(bar_dict))

            # Cache candles if we have enough data (near end of first hour)
            # This ensures cached data is available after first hour ends
            if len(candles) >= 45:  # 45+ minutes of first hour
                self._cache_first_hour_candles(symbol, candles)

            return candles

        except Exception as e:
            logger.error(f"Exception fetching first hour bars for {symbol}: {e}")
            return []


# ---------------------------------------------------------------------------
# ATR Indicator (standalone utility)
# ---------------------------------------------------------------------------

class ATRIndicator:
    """Average True Range indicator for real-time calculation"""

    def __init__(self, period: int = 14):
        self.period = period
        self.tr_values: List[float] = []
        self.atr_values: List[float] = []

    def calculate_tr(self, current_candle: Candle, previous_candle: Optional[Candle] = None) -> float:
        """Calculate True Range for current candle"""
        if previous_candle is None:
            return current_candle.high - current_candle.low

        return max(
            current_candle.high - current_candle.low,
            abs(current_candle.high - previous_candle.close),
            abs(current_candle.low - previous_candle.close)
        )

    # def add_candle(self, current_candle: Candle, previous_candle: Optional[Candle] = None) -> float:
    #     """Add candle and calculate ATR"""
    #     tr = self.calculate_tr(current_candle, previous_candle)
    #     self.tr_values.append(tr)
    #
    #     if len(self.tr_values) == 1:
    #         atr = tr
    #     elif len(self.tr_values) < self.period:
    #         atr = sum(self.tr_values) / len(self.tr_values)
    #     else:
    #         if len(self.atr_values) == 0:
    #             atr = sum(self.tr_values[:self.period]) / self.period
    #         else:
    #             atr = ((self.atr_values[-1] * (self.period - 1)) + tr) / self.period
    #
    #     self.atr_values.append(atr)
    #     return atr
    def add_candle(self, current_candle: Candle, previous_candle: Optional[Candle] = None) -> float:
        tr = self.calculate_tr(current_candle, previous_candle)
        self.tr_values.append(tr)
        alpha = 1 / self.period

        if len(self.atr_values) == 0:
            atr = tr  # First bar: ATR = TR (same as ewm adjust=False)
        else:
            atr = alpha * tr + (1 - alpha) * self.atr_values[-1]

        self.atr_values.append(atr)
        return atr

    def get_current_atr(self) -> Optional[float]:
        return self.atr_values[-1] if self.atr_values else None

    def get_atr_values(self) -> List[float]:
        return self.atr_values.copy()


# ---------------------------------------------------------------------------
# SuperTrend Indicator
# ---------------------------------------------------------------------------

class SuperTrendIndicator:
    """SuperTrend indicator"""

    def _rma(self, series: pd.Series, length: int) -> pd.Series:
        return series.ewm(alpha=1 / length, adjust=False).mean()

    def _atr(self, df: pd.DataFrame, length: int) -> pd.Series:
        h, l, c = df["high"], df["low"], df["close"]
        pc = c.shift(1)
        tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
        return self._rma(tr, length)

    def _ma(self, series: pd.Series, length: int, kind: str) -> pd.Series:
        k = kind.lower()
        if k == "ema":
            return series.ewm(span=length, adjust=False).mean()
        if k == "sma":
            return series.rolling(length).mean()
        if k == "rma":
            return self._rma(series, length)
        if k == "wma":
            w = np.arange(1, length + 1)
            return series.rolling(length).apply(lambda x: np.dot(x, w) / w.sum(), raw=True)
        raise ValueError(f"Unknown ma_kind '{kind}' (use: ema|sma|rma|wma)")

    def _candles_to_df(self, candles: List[Candle]) -> pd.DataFrame:
        df = pd.DataFrame([{
            "timestamp": pd.to_datetime(c.timestamp, utc=True),
            "open": float(c.open), "high": float(c.high),
            "low": float(c.low), "close": float(c.close),
            "volume": int(c.volume)
        } for c in candles]).sort_values("timestamp").reset_index(drop=True)
        return df

    def calculate(
        self,
        candles: List[Candle],
        atr_length: int = 6,
        factor: float = 0.55,
        ma_length: int = 9,
        ma_kind: str = "ema",
        backfill_initial: bool = True
    ) -> List[Candle]:
        """
        Computes Supertrend variant and returns a NEW list of Candle objects with:
          - candle.supertrend = +1 (up) or -1 (down)
          - candle.tsl        = trailing stop line value
        """
        if not candles:
            return []

        df = self._candles_to_df(candles)
        hl2 = (df["high"] + df["low"]) / 2.0
        baseline = self._ma(hl2, ma_length, ma_kind)
        atr_vals = self._atr(df, atr_length)

        upper = baseline + factor * atr_vals
        lower = baseline - factor * atr_vals

        n = len(df)
        trend = pd.Series(index=df.index, dtype=float)
        tsl = pd.Series(index=df.index, dtype=float)

        valid = upper.notna() & lower.notna()
        if not valid.any():
            trend[:] = 1.0
            tsl[:] = df["close"]
        else:
            seed = int(valid.idxmax())
            trend.iloc[seed] = 1.0
            tsl.iloc[seed] = float(lower.iloc[seed])

            for i in range(seed + 1, n):
                c = float(df["close"].iloc[i])

                if trend.iloc[i - 1] == 1.0:
                    if pd.notna(lower.iloc[i - 1]):
                        lower.iloc[i] = max(lower.iloc[i], lower.iloc[i - 1]) if pd.notna(lower.iloc[i]) else \
                            lower.iloc[i - 1]
                else:
                    if pd.notna(upper.iloc[i - 1]):
                        upper.iloc[i] = min(upper.iloc[i], upper.iloc[i - 1]) if pd.notna(upper.iloc[i]) else \
                            upper.iloc[i - 1]

                if trend.iloc[i - 1] == 1.0 and pd.notna(lower.iloc[i]) and c < lower.iloc[i]:
                    trend.iloc[i] = -1.0
                    tsl.iloc[i] = float(upper.iloc[i])
                elif trend.iloc[i - 1] == -1.0 and pd.notna(upper.iloc[i]) and c > upper.iloc[i]:
                    trend.iloc[i] = 1.0
                    tsl.iloc[i] = float(lower.iloc[i])
                else:
                    trend.iloc[i] = trend.iloc[i - 1]
                    tsl.iloc[i] = float(lower.iloc[i]) if trend.iloc[i] == 1.0 else float(upper.iloc[i])

                if pd.isna(tsl.iloc[i]):
                    tsl.iloc[i] = tsl.iloc[i - 1]

            if backfill_initial and seed > 0:
                trend.iloc[:seed] = trend.iloc[seed]
                tsl.iloc[:seed] = tsl.iloc[seed]

        trend = trend.ffill().bfill().astype(int)
        tsl = tsl.ffill().bfill().astype(float)

        out: List[Candle] = []
        for i, c in enumerate(candles):
            out.append(replace(c, supertrend=int(trend.iloc[i]), tsl=float(tsl.iloc[i])))
        return out