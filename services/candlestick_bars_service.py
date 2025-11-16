from dataclasses import dataclass, replace
from datetime import datetime, time, timedelta, timezone
from typing import List, Dict, Optional, Protocol, Tuple
import statistics
import math
from enum import Enum
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytz
import sqlite3
from typing import List, Dict
import aiohttp
import talib as ta
from prompt_toolkit.key_binding.bindings.emacs import load_emacs_shift_selection_bindings

from services.candle_models import Candle,ZigZagSignal, ZigZagState, ZigZagSignalType
from services.order_flow_analyzer import OrderFlowAnalyzer
from services.zigzag_service import ZigZagIndicator
from config.settings import (
    DATABASE_PATH, API_KEY, API_SECRET, BASE_URL,
    LOG_LEVEL, TRADERPOST_URL, TICKERS_FILE
)

class CandleStickBarService:
    def __init__(self, db_path: str):
        self.headers = {
            "APCA-API-KEY-ID": API_KEY,
            "APCA-API-SECRET-KEY": API_SECRET
        }
        self.db_path = db_path
        self._cache = {}  # { (symbol, timeframe): [bars] }
        self.pst_tz = pytz.timezone('US/Pacific')
        self.est_tz = pytz.timezone('US/Eastern')

        # Market hours in PST (6:30 AM to 1:00 PM PST)
        self.market_start_pst = time(6, 30)
        self.market_end_pst = time(13, 0)

    def is_market_hours(self) -> bool:
        """Check if current time is within market hours (6:30 AM to 1:00 PM PST)."""
        now_pst = datetime.now(self.pst_tz).time()

        # Check if it's a weekday (Monday = 0, Sunday = 6)
        if datetime.now(self.pst_tz).weekday() >= 5:  # Saturday or Sunday
            return False

        return self.market_start_pst <= now_pst <= self.market_end_pst

    def get_database_bars(self, symbol: str, timeframe: str = "15min", limit: int = 100) -> List[Dict]:
        """Fetch bars from local database with EMA values."""
        table_name = f"candles_{timeframe}"

        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()

            query = f"""
                SELECT timestamp, open, high, low, close, volume, vwap, ema_8, ema_20, ema_39
                FROM {table_name}
                WHERE symbol = ?
                ORDER BY timestamp DESC
                LIMIT ?
            """
            # AND timestamp < '2025-08-28 14:14:00+00:00'
            cursor.execute(query, (symbol.upper(), limit))
            rows = cursor.fetchall()

            bars = []
            for row in rows:
                bars.append({
                    'timestamp': pd.to_datetime(row[0], utc=True).to_pydatetime(),
                    'open': float(row[1]),
                    'high': float(row[2]),
                    'low': float(row[3]),
                    'close': float(row[4]),
                    'volume': int(row[5]),
                    'vwap': float(row[6]) if row[6] is not None else 0.0,
                    'ema8': float(row[7]) if row[7] is not None else None,
                    'ema20': float(row[8]) if row[8] is not None else None,
                    'ema39': float(row[9]) if row[9] is not None else None,
                })

            # Reverse to get chronological order (oldest first)
            bars.reverse()
            conn.close()

            return bars

        except sqlite3.Error as e:
            print(f"Database error fetching {symbol} bars: {e}")
            return []
        except Exception as e:
            print(f"Error fetching database bars for {symbol}: {e}")
            return []

    async def get_session_bars(self, symbol: str, timeframe: str) -> List[Candle]:
        """Fetch real-time bars from Alpaca API without EMA or VWAP calculations."""
        url = f"{BASE_URL}/stocks/bars"
        utc = pytz.UTC
        today = datetime.now(self.pst_tz).date()

        dt_pst = self.pst_tz.localize(datetime.combine(today, time(6, 30)))
        dt_utc = dt_pst.astimezone(utc)

        params = {
            'symbols': symbol,
            'timeframe': timeframe,
            'start': dt_utc.isoformat(),
            'end': datetime.now(utc).isoformat(),
            'adjustment': 'raw',
            'sort': 'asc'
        }

        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(url, headers=self.headers, params=params) as response:
                    if response.status == 200:
                        data = await response.json()
                        candles = []
                        current_time_utc = datetime.now(utc)

                        if symbol in data.get('bars', {}):
                            for bar in data['bars'][symbol]:
                                utc_time = datetime.fromisoformat(bar['t'].replace('Z', '+00:00'))

                                # Skip bars that are too recent
                                time_diff_seconds = (current_time_utc - utc_time).total_seconds()
                                if time_diff_seconds < int(timeframe[:-3]) * 60 - 0.1:
                                    continue

                                candle = Candle(
                                    timestamp=utc_time,
                                    open=float(bar['o']),
                                    high=float(bar['h']),
                                    low=float(bar['l']),
                                    close=float(bar['c']),
                                    volume=int(bar['v'])
                                )
                                candles.append(candle)

                            # Sort by timestamp to ensure chronological order
                            candles.sort(key=lambda x: x.timestamp)

                        return candles
                    else:
                        print(f"Error fetching bars for {symbol}: {response.status}")
                        return []
        except Exception as e:
            print(f"Exception fetching bars for {symbol}: {e}")
            return []

    async def get_realtime_bars(self, symbol: str, timeframe: str, last_ema8: float, last_ema20: float, last_ema39: float,
                                load_history: bool = False) -> List[Dict]:
        """Fetch real-time bars from Alpaca API and calculate VWAP and incremental EMAs."""
        url = f"{BASE_URL}/stocks/bars"
        utc = pytz.UTC
        today = datetime.now(self.pst_tz).date()
        if load_history:
            # If loading history, go back 10 days to ensure coverage
            today -= timedelta(days=5)
        dt_pst = self.pst_tz.localize(datetime.combine(today, time(6, 30)))
        dt_utc = dt_pst.astimezone(utc)

        params = {
            'symbols': symbol,
            'timeframe': timeframe,
            'start': dt_utc.isoformat(),
            'end': datetime.now(utc).isoformat(),
            'adjustment': 'raw',
            'sort': 'asc'  # Changed to ascending for chronological order
        }

        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(url, headers=self.headers, params=params) as response:
                    if response.status == 200:
                        data = await response.json()
                        bars = []
                        current_time_utc = datetime.now(utc)

                        if symbol in data.get('bars', {}):
                            raw_bars = []

                            # First pass: collect and filter bars
                            for bar in data['bars'][symbol]:
                                utc_time = datetime.fromisoformat(bar['t'].replace('Z', '+00:00'))

                                # Skip bars that are too recent
                                time_diff_seconds = (current_time_utc - utc_time).total_seconds()
                                if time_diff_seconds < int(timeframe[:-3]) * 60 - 0.1:
                                    continue

                                raw_bars.append({
                                    'timestamp': utc_time,
                                    'open': float(bar['o']),
                                    'high': float(bar['h']),
                                    'low': float(bar['l']),
                                    'close': float(bar['c']),
                                    'volume': int(bar['v'])
                                })

                            # Sort by timestamp to ensure chronological order
                            raw_bars.sort(key=lambda x: x['timestamp'])

                            # Second pass: calculate VWAP and incremental EMAs
                            cumulative_pv = 0
                            cumulative_volume = 0
                            cumulative_pv2 = 0.0  # Σ(typical_price^2 * volume)
                            vwap_data = []
                            current_ema8 = last_ema8 if last_ema8 else None
                            current_ema20 = last_ema20 if last_ema20 else None
                            current_ema39 = last_ema39 if last_ema39 else None
                            vwap_history = []

                            # Calculate rolling VWAP slope (using last 5 periods)
                            slope_periods = 2
                            rolling_slope = 0.0
                            # EMA multipliers
                            alpha_8 = 2 / (8 + 1)    # 0.222222
                            alpha_20 = 2 / (20 + 1)  # 0.095238
                            alpha_39 = 2 / (39 + 1)  # 0.05

                            for bar in raw_bars:
                                # Calculate typical price for VWAP
                                typical_price = (bar['high'] + bar['low'] + bar['close']) / 3

                                # Update cumulative values for VWAP
                                cumulative_pv += typical_price * bar['volume']
                                cumulative_pv2 += (typical_price ** 2) * bar['volume']
                                cumulative_volume += bar['volume']
                                vwap_data.append((typical_price, bar['volume']))
                                # Calculate VWAP
                                vwap = round(cumulative_pv / cumulative_volume, 2) if cumulative_volume > 0 else 0.00
                                sum_squared_deviations = 0.0
                                for price, volume in vwap_data:
                                    deviation = price - vwap
                                    sum_squared_deviations += (deviation ** 2) * volume

                                variance = sum_squared_deviations / cumulative_volume
                                std_dev = variance ** 0.5

                                bar[f'vwap_upper'] = round(vwap + std_dev, 2)
                                bar[f'vwap_lower'] = round(vwap - std_dev, 2)

                                vwap_history.append(vwap)

                                if len(vwap_history) >= slope_periods:
                                    # Keep only recent VWAP values for slope calculation
                                    # if len(vwap_history) > slope_periods:
                                    #     vwap_history = vwap_history[-slope_periods:]

                                    # Calculate simple linear regression slope
                                    n = len(vwap_history)
                                    x_values = list(range(n))
                                    y_values = vwap_history

                                    x_mean = sum(x_values) / n
                                    y_mean = sum(y_values) / n

                                    numerator = sum((x_values[j] - x_mean) * (y_values[j] - y_mean) for j in range(n))
                                    denominator = sum((x_values[j] - x_mean) ** 2 for j in range(n))

                                    if denominator != 0:
                                        rolling_slope = round(numerator / denominator, 4)

                                # Calculate incremental EMAs
                                close_price = bar['close']

                                if current_ema8 is not None:
                                    current_ema8 = round((close_price * alpha_8) + (current_ema8 * (1 - alpha_8)), 2)
                                else:
                                    current_ema8 = close_price

                                if current_ema20 is not None:
                                    current_ema20 = round((close_price * alpha_20) + (current_ema20 * (1 - alpha_20)),
                                                          2)
                                else:
                                    current_ema20 = close_price  # First value

                                if current_ema39 is not None:
                                    current_ema39 = round((close_price * alpha_39) + (current_ema39 * (1 - alpha_39)),
                                                          2)
                                else:
                                    current_ema39 = close_price  # First value

                                # Add calculated values to the bar
                                bar['vwap'] = vwap
                                bar['vwap_slope'] = rolling_slope
                                bar['ema8'] = current_ema8
                                bar['ema20'] = current_ema20
                                bar['ema39'] = current_ema39

                                bars.append(bar)

                        return bars
                    else:
                        print(f"Error fetching bars for {symbol}: {response.status}")
                        return []
        except Exception as e:
            print(f"Exception fetching bars for {symbol}: {e}")
            return []

    def is_bar_in_market_hours(self, timestamp: datetime) -> bool:
        """Check if a bar timestamp is within market hours."""
        # Convert to PST if needed
        if timestamp.tzinfo is None:
            timestamp = self.est_tz.localize(timestamp)

        pst_time = timestamp.astimezone(self.pst_tz)
        bar_time = pst_time.time()

        # Check weekday
        if pst_time.weekday() >= 5:  # Weekend
            return False

        return self.market_start_pst <= bar_time <= self.market_end_pst

    async def get_combined_bars(self, symbol: str, timeframe: str = "15min", limit: int = 100) -> List[Candle]:
        """
        Get combined bars from database and real-time data.
        During market hours: database + real-time data
        After hours: database data only
        """
        # Always get database data first
        db_bars = self.get_database_bars(symbol, timeframe, limit)
        candles = []
        # If not in market hours, just return database data
        if self.is_market_hours():
            # During market hours, combine with real-time data
            # Get the timestamp and EMAs of the latest database bar
            latest_db_timestamp = None
            latest_bar_ema8 = None
            latest_bar_ema20 = None
            latest_bar_ema39 = None

            if db_bars:
                latest_db_timestamp = db_bars[-1]['timestamp']
                latest_bar_ema8 = db_bars[-1].get('ema8')
                latest_bar_ema20 = db_bars[-1].get('ema20')
                latest_bar_ema39 = db_bars[-1].get('ema39')

            load_history = len(db_bars) == 0
            # Fetch real-time data with EMA continuation
            rt_timeframe = timeframe.replace("min", "Min")  # Convert to API format
            realtime_bars = await self.get_realtime_bars(
                symbol,
                rt_timeframe,
                latest_bar_ema8 or 0.0,
                latest_bar_ema20 or 0.0,
                latest_bar_ema39 or 0.0,
                load_history=load_history
            )

            # Combine database and real-time data
            combined_bars = db_bars.copy()

            # Add real-time bars that are newer than database data
            for rt_bar in realtime_bars:
                if not latest_db_timestamp or rt_bar['timestamp'] > latest_db_timestamp:
                    # Check for duplicates based on timestamp
                    if not any(bar['timestamp'] == rt_bar['timestamp'] for bar in combined_bars):
                        combined_bars.append(rt_bar)

            # Sort by timestamp to ensure chronological order
            combined_bars.sort(key=lambda x: x['timestamp'])

            # Limit to requested number of bars (keep the most recent ones)
            if len(combined_bars) > limit:
                combined_bars = combined_bars[-limit:]

            for bar in combined_bars:
                candle = Candle(
                    timestamp=bar['timestamp'],
                    open=bar['open'],
                    high=bar['high'],
                    low=bar['low'],
                    close=bar['close'],
                    volume=bar['volume'],
                    timeframe=5 if timeframe == "5min" else 15,
                    vwap=bar.get('vwap'),
                    vwap_upper=bar.get('vwap_upper'),
                    vwap_lower=bar.get('vwap_lower'),
                    ema8=bar.get('ema8'),
                    ema20=bar.get('ema20'),
                    ema39=bar.get('ema39'),
                    vwap_slope=bar.get('vwap_slope')
                )
                candles.append(candle)
        else:
            for bar in db_bars:
                candle = Candle(
                    timestamp=bar['timestamp'],
                    open=bar['open'],
                    high=bar['high'],
                    low=bar['low'],
                    close=bar['close'],
                    volume=bar['volume'],
                    timeframe=5 if timeframe == "5min" else 15,
                    vwap=bar.get('vwap'),
                    ema8=bar.get('ema8'),
                    ema20=bar.get('ema20'),
                    ema39=bar.get('ema39'),
                    vwap_slope=0.0
                )
                candles.append(candle)
            # Sort candles by timestamp to ensure chronological order
        candles.sort(key=lambda x: x.timestamp)

        zInd = ZigZagIndicator()
        zInd.calculate(symbol, candles)
        ofa = OrderFlowAnalyzer()
        candles = ofa.enrich_all_sessions(candles)
        # Initialize ATR indicator

        supertrend_indicator = SuperTrendIndicator()
        try:
            if timeframe == "15min":
                atr_indicator = ATRIndicator(period=6)

                for i, candle in enumerate(candles):
                    # Calculate ATR for each candle
                    prev_candle = candles[i - 1] if i > 0 else None
                    atr_value = atr_indicator.add_candle(candle, prev_candle)

                    # Add ATR to candle
                    candle.atr = atr_value
                # Fill Supertrend values onto candles
                candles = supertrend_indicator.calculate(candles, atr_length=6, factor=0.55, ma_length=9, ma_kind="ema",
                                                         backfill_initial=True)
                candles = self.calculate_adx_tv(candles)
            else:
                atr_indicator = ATRIndicator(period=10)

                for i, candle in enumerate(candles):
                    # Calculate ATR for each candle
                    prev_candle = candles[i - 1] if i > 0 else None
                    atr_value = atr_indicator.add_candle(candle, prev_candle)

                    # Add ATR to candle
                    candle.atr = atr_value

                candles = supertrend_indicator.calculate(candles, atr_length=18, factor=1.25, ma_length=8,
                                                         ma_kind="ema", backfill_initial=True)

                candles = self.calculate_adx_tv(candles, 12, 10)
        except Exception as e:
            print (f"Error calculating SuperTrend for {symbol}: {e}")


        return candles

    async def get_5min_bars(self, symbol: str, limit: int = 100) -> List[Candle]:
        """Get combined 5-minute bars."""
        return await self.get_combined_bars(symbol, "5min", limit)

    async def get_15min_bars(self, symbol: str, limit: int = 100) -> List[Candle]:
        """Get combined 15-minute bars."""
        return await self.get_combined_bars(symbol, "15min", limit)

    async def get_last_quote_async(self, session: aiohttp.ClientSession, symbol: str):
        """Get the latest quote for a symbol."""
        url = f"{BASE_URL}/stocks/{symbol}/quotes/latest"
        try:
            async with session.get(url, headers=self.headers) as response:
                response.raise_for_status()
                data = await response.json()
                return data["quote"]
        except Exception as e:
            print(f"Error fetching quote for {symbol}: {e}")
            return None
    def calculate_adx_tv(self,
            candles: List[Candle],
            length: int = 10,
            avg_length: int = 9
    ) -> List[Candle]:
        """
        Calculate DI+, DI-, ADX, and SMA(ADX) using Wilder-style smoothing,
        matching the given Pine Script.

        Args:
            candles: List of Candle objects in chronological order (oldest -> newest)
            length: ADX period (len in Pine)
            avg_length: SMA period for ADX (avg in Pine)

        Returns:
            List of dicts per candle with keys: 'di_plus', 'di_minus', 'adx', 'adx_sma'
            (values may be None for early candles where not enough data)
        """
        n = len(candles)
        if n < 2:
            # Not enough data to compute anything
            return candles

        # Storage
        results: List[Dict[str, Optional[float]]] = []

        # Wilder smoothed values
        smoothed_tr: float = 0.0
        smoothed_dm_plus: float = 0.0
        smoothed_dm_minus: float = 0.0

        # For SMA(ADX)
        adx_values: List[float] = []  # to compute SMA over avg_length

        for i, candle in enumerate(candles):
            if i == 0:
                # First bar: can't compute TR/DM; treat as zeros
                di_plus = di_minus = adx = adx_sma = None
                results.append({
                    "di_plus": di_plus,
                    "di_minus": di_minus,
                    "adx": adx,
                    "adx_sma": adx_sma,
                })
                candle.di_plus = di_plus
                candle.di_minus = di_minus
                candle.adx = adx
                candle.adx_sma = adx_sma

            prev = candles[i - 1]
            high = candle.high
            low = candle.low
            close = candle.close

            prev_high = prev.high
            prev_low = prev.low
            prev_close = prev.close

            # --- True Range (TR) ---
            tr1 = high - low
            tr2 = abs(high - prev_close)
            tr3 = abs(low - prev_close)
            true_range = max(tr1, tr2, tr3)

            # --- Directional Movements (DM+ / DM-) ---
            up_move = high - prev_high
            down_move = prev_low - low

            dm_plus = up_move if (up_move > 0 and up_move > down_move) else 0.0
            dm_minus = down_move if (down_move > 0 and down_move > up_move) else 0.0

            # --- Wilder smoothing (matching Pine's recursive formula) ---
            # Smoothed = nz(prev) - nz(prev)/length + current
            # Here nz(prev) is just prev value or 0.0, which we already satisfy by init=0.
            smoothed_tr = smoothed_tr - (smoothed_tr / length) + true_range
            smoothed_dm_plus = smoothed_dm_plus - (smoothed_dm_plus / length) + dm_plus
            smoothed_dm_minus = smoothed_dm_minus - (smoothed_dm_minus / length) + dm_minus

            # --- DI+ / DI- ---
            if smoothed_tr == 0:
                di_plus = 0.0
                di_minus = 0.0
            else:
                di_plus = (smoothed_dm_plus / smoothed_tr) * 100.0
                di_minus = (smoothed_dm_minus / smoothed_tr) * 100.0

            # --- DX ---
            sum_di = di_plus + di_minus
            if sum_di == 0:
                dx = 0.0
            else:
                dx = (abs(di_plus - di_minus) / sum_di) * 100.0

            # --- ADX = SMA(DX, length) ---
            adx_values.append(dx)
            if len(adx_values) < length:
                adx = None
            else:
                # Simple moving average of most recent `length` DX values
                window = adx_values[-length:]
                adx = sum(window) / float(length)

            # --- SMA(ADX, avg_length) ---
            # Only compute when we have enough ADX values (non-None)
            if adx is None:
                adx_sma = None
            else:
                # Collect non-None ADX values so far
                # (by construction, adx_values aligns with dx, not with 'adx',
                #  so we build a separate list of valid adx's)
                # Simpler: maintain another list as we go.
                # To avoid complexity, recompute from results.
                # (This is fine for typical candle counts; optimize later if needed.)
                valid_adx_list = [r["adx"] for r in results if r["adx"] is not None]
                valid_adx_list.append(adx)
                if len(valid_adx_list) < avg_length:
                    adx_sma = None
                else:
                    sma_window = valid_adx_list[-avg_length:]
                    adx_sma = sum(sma_window) / float(avg_length)

            result_row = {
                "di_plus": di_plus,
                "di_minus": di_minus,
                "adx": adx,
                "adx_sma": adx_sma,
            }
            results.append(result_row)

            candle.di_plus = di_plus
            candle.di_minus = di_minus
            candle.adx = adx
            candle.adx_sma = adx_sma

        return candles
class ATRIndicator:
    """Average True Range indicator"""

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

    def add_candle(self, current_candle: Candle, previous_candle: Optional[Candle] = None) -> float:
        """Add candle and calculate ATR"""
        tr = self.calculate_tr(current_candle, previous_candle)
        self.tr_values.append(tr)

        # Calculate ATR using Wilder's smoothing
        if len(self.tr_values) == 1:
            atr = tr
        elif len(self.tr_values) < self.period:
            atr = sum(self.tr_values) / len(self.tr_values)
        else:
            if len(self.atr_values) == 0:
                atr = sum(self.tr_values[:self.period]) / self.period
            else:
                atr = ((self.atr_values[-1] * (self.period - 1)) + tr) / self.period

        self.atr_values.append(atr)
        return atr

    def get_current_atr(self) -> Optional[float]:
        """Get current ATR value"""
        return self.atr_values[-1] if self.atr_values else None

    def get_atr_values(self) -> List[float]:
        """Get all ATR values"""
        return self.atr_values.copy()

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

    # ---------- main: fill Supertrend onto Candle objects ----------
    def calculate(self,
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
        Warmup/backfill is handled so every candle has values.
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

        # find first index where bands valid
        valid = upper.notna() & lower.notna()
        if not valid.any():
            # if never valid, default to flat uptrend with tsl = close
            trend[:] = 1.0
            tsl[:] = df["close"]
        else:
            seed = int(valid.idxmax())
            # seed values
            trend.iloc[seed] = 1.0
            tsl.iloc[seed] = float(lower.iloc[seed])

            # forward compute with carry/flip
            for i in range(seed + 1, n):
                c = float(df["close"].iloc[i])
                # carry bands
                if trend.iloc[i - 1] == 1.0:
                    if pd.notna(lower.iloc[i - 1]):
                        lower.iloc[i] = max(lower.iloc[i], lower.iloc[i - 1]) if pd.notna(lower.iloc[i]) else \
                        lower.iloc[i - 1]
                else:
                    if pd.notna(upper.iloc[i - 1]):
                        upper.iloc[i] = min(upper.iloc[i], upper.iloc[i - 1]) if pd.notna(upper.iloc[i]) else \
                        upper.iloc[i - 1]

                # flips
                if trend.iloc[i - 1] == 1.0 and pd.notna(lower.iloc[i]) and c < lower.iloc[i]:
                    trend.iloc[i] = -1.0
                    tsl.iloc[i] = float(upper.iloc[i])
                elif trend.iloc[i - 1] == -1.0 and pd.notna(upper.iloc[i]) and c > upper.iloc[i]:
                    trend.iloc[i] = 1.0
                    tsl.iloc[i] = float(lower.iloc[i])
                else:
                    trend.iloc[i] = trend.iloc[i - 1]
                    tsl.iloc[i] = float(lower.iloc[i]) if trend.iloc[i] == 1.0 else float(upper.iloc[i])

                # retain previous tsl if NaN
                if pd.isna(tsl.iloc[i]):
                    tsl.iloc[i] = tsl.iloc[i - 1]

            # backfill earlier bars if requested
            if backfill_initial and seed > 0:
                trend.iloc[:seed] = trend.iloc[seed]
                tsl.iloc[:seed] = tsl.iloc[seed]

        # final defensive fills
        trend = trend.ffill().bfill().astype(int)
        tsl = tsl.ffill().bfill().astype(float)

        # write back onto Candle objects (preserving original order)
        out: List[Candle] = []
        for i, c in enumerate(candles):
            out.append(replace(c, supertrend=int(trend.iloc[i]), tsl=float(tsl.iloc[i])))
        return out
