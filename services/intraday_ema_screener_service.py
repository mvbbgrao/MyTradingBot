#!/usr/bin/env python3
"""
IntraDay EMA Screener Service
Scans tickers where 1-minute candle closes above EMA 300.
Uses PostgreSQL ema_1min_daily for seeding and Alpaca for real-time 1-min bars.

Schedule: Runs at 14, 29, 44, 59 minutes past the hour during market hours.
"""

import asyncio
import logging
import csv
import os
import aiohttp
import psycopg2
from psycopg2.extras import RealDictCursor
from datetime import datetime, timedelta, time
from pathlib import Path
from typing import List, Dict, Optional, Set
import pytz

from config.settings import (
    DATABASE_PATH, API_KEY, API_SECRET, BASE_URL,
    LOG_LEVEL, TICKERS_FILE
)
from services.alpaca_service import AlpacaService


class IntraDayEMAScreenerService:
    """
    Service to scan tickers where 1-minute candle closes above EMA 300.

    Data Sources:
    - EMA 300 seed: PostgreSQL ema_1min_daily table (at market open)
    - Real-time bars: Alpaca API (1-minute candles)

    Outputs:
    - tickers.txt: Tickers passing the filter (appended)
    - ema_calculations.csv: All EMA calculations with timestamps
    """

    def __init__(self,
                 input_file_path: str = "data/input_to_screener.txt",
                 ticker_file_path: str = None,
                 max_concurrent: int = 20,
                 logger: Optional[logging.Logger] = None):
        """
        Initialize the EMA Screener Service.

        Args:
            input_file_path: Path to input tickers file
            ticker_file_path: Path to output tickers file (default from config)
            max_concurrent: Maximum concurrent API calls (default: 20)
            logger: Optional logger instance
        """
        # File paths
        self.input_file_path = Path(input_file_path)
        self.ticker_file_path = Path(ticker_file_path or TICKERS_FILE)
        self.data_dir = self.ticker_file_path.parent
        self.backup_dir = self.data_dir / "ticker_backups"
        self.ema_csv_path = self.data_dir / "ema_calculations.csv"

        # Create directories if needed
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.backup_dir.mkdir(exist_ok=True)

        # Logger
        self.logger = logger or logging.getLogger(__name__)

        # Timezone
        self.pst = pytz.timezone('US/Pacific')
        self.utc = pytz.UTC

        # Alpaca service
        self.alpaca_service = AlpacaService(
            api_key=API_KEY,
            api_secret=API_SECRET,
            base_url=BASE_URL
        )

        # Database DSN
        self.pg_dsn = DATABASE_PATH

        # EMA configuration
        self.ema_period = 300
        self.bars_per_scan = 15  # Fetch ~15 bars per scan (covers 15 min interval)

        # Parallel processing
        self.max_concurrent = max_concurrent

        # State tracking
        self.ema_state: Dict[str, Dict] = {}  # {symbol: {ema_300, last_bar_time, close}}
        self.current_tickers: Set[str] = set()
        self.last_download_time: Optional[datetime] = None
        self.download_count = 0
        self._last_seed_date: Optional[datetime] = None  # Track when we last fetched from DB

        # Session for HTTP requests (created in initialize with connection pooling)
        self.session: Optional[aiohttp.ClientSession] = None

        # Retry configuration for Alpaca API calls
        self._max_retries = 5
        self._retry_backoff_base = 1.0  # seconds: 1, 2, 4, 8, 16

        # Service state
        self.is_running = False
        self.download_task = None

    # -----------------------------------------------------------------------
    # Initialization & Cleanup
    # -----------------------------------------------------------------------

    async def initialize(self):
        """Initialize the service (create HTTP session with connection pooling, load state)."""
        if not self.session or self.session.closed:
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
            self.session = aiohttp.ClientSession(
                connector=connector,
                timeout=timeout,
            )

        # Load EMA state from CSV if exists and is from today
        self._load_ema_state_from_csv()

        self.logger.info("IntraDay EMA Screener Service initialized")

    async def cleanup(self):
        """Cleanup resources."""
        if self.session and not self.session.closed:
            await self.session.close()
            self.session = None

    # -----------------------------------------------------------------------
    # Retry Helper
    # -----------------------------------------------------------------------

    async def _fetch_bars_with_retry(self, symbol: str, start_time: datetime) -> Optional[List[Dict]]:
        """
        Fetch recent 1-minute bars from Alpaca with exponential backoff retry.

        Retries on:
        - aiohttp connection errors / timeouts
        - HTTP 429 (rate limit) and 5xx (server errors)

        Args:
            symbol: Ticker symbol
            start_time: Start time for bars

        Returns:
            List of bars or None if all retries exhausted
        """
        for attempt in range(self._max_retries + 1):
            try:
                bars = await self.alpaca_service.fetch_bars(
                    session=self.session,
                    symbol=symbol,
                    start_time=start_time,
                    timeframe="1Min",
                    limit=self.bars_per_scan
                )
                return bars

            except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                if attempt < self._max_retries:
                    wait = self._retry_backoff_base * (2 ** attempt)
                    self.logger.warning(
                        f"Alpaca connection error for {symbol} "
                        f"(attempt {attempt + 1}/{self._max_retries + 1}): "
                        f"{type(e).__name__}: {str(e)[:120]}, "
                        f"retrying in {wait:.1f}s"
                    )
                    await asyncio.sleep(wait)
                else:
                    self.logger.error(
                        f"Alpaca request failed for {symbol} after "
                        f"{self._max_retries + 1} attempts: {e}"
                    )
                    return None

            except Exception as e:
                # Non-retryable errors (e.g. parsing, key errors)
                err_str = str(e).lower()
                is_retryable = any(kw in err_str for kw in
                                   ["max retries", "429", "rate limit", "timeout",
                                    "connection", "503", "502", "500"])

                if is_retryable and attempt < self._max_retries:
                    wait = self._retry_backoff_base * (2 ** attempt)
                    self.logger.warning(
                        f"Retryable error for {symbol} "
                        f"(attempt {attempt + 1}/{self._max_retries + 1}): "
                        f"{type(e).__name__}: {str(e)[:120]}, "
                        f"retrying in {wait:.1f}s"
                    )
                    await asyncio.sleep(wait)
                else:
                    self.logger.error(f"Error fetching bars for {symbol}: {e}")
                    return None

        return None

    # -----------------------------------------------------------------------
    # Database Methods
    # -----------------------------------------------------------------------

    def _get_pg_conn(self):
        """Get a PostgreSQL connection."""
        return psycopg2.connect(self.pg_dsn)

    def _fetch_ema_seeds_from_db(self, symbols: List[str]) -> Dict[str, float]:
        """
        Fetch EMA 300 seeds from ema_1min_daily table.
        Gets the most recent session's closing EMA 300 for each symbol.

        Args:
            symbols: List of ticker symbols

        Returns:
            Dict mapping symbol to EMA 300 value
        """
        if not symbols:
            return {}

        seeds = {}
        conn = self._get_pg_conn()
        cur = conn.cursor(cursor_factory=RealDictCursor)

        try:
            # Get the most recent EMA 300 for each symbol
            cur.execute("""
                        SELECT DISTINCT
                        ON (symbol)
                            symbol, session_date, ema_300, session_close
                        FROM ema_1min_daily
                        WHERE symbol = ANY (%s)
                          AND ema_300 IS NOT NULL
                        ORDER BY symbol, session_date DESC
                        """, (symbols,))

            for row in cur.fetchall():
                seeds[row['symbol']] = {
                    'ema_300': float(row['ema_300']),
                    'session_date': row['session_date'],
                    'session_close': float(row['session_close']) if row['session_close'] else None
                }

            self.logger.info(f"Fetched EMA 300 seeds for {len(seeds)}/{len(symbols)} symbols from database")

        except Exception as e:
            self.logger.error(f"Error fetching EMA seeds from database: {e}")
        finally:
            cur.close()
            conn.close()

        return seeds

    # -----------------------------------------------------------------------
    # EMA State Management (CSV)
    # -----------------------------------------------------------------------

    def _load_ema_state_from_csv(self):
        """
        Load EMA state from CSV file.
        Only loads if the data is from today's trading session.
        """
        if not self.ema_csv_path.exists():
            self.logger.info("No existing EMA calculations CSV found")
            return

        try:
            today = datetime.now(self.pst).date()
            loaded_count = 0

            with open(self.ema_csv_path, 'r', newline='') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    # Parse last_bar_time to check if it's from today
                    last_bar_time_str = row.get('last_bar_time', '')
                    if not last_bar_time_str:
                        continue

                    try:
                        last_bar_time = datetime.fromisoformat(last_bar_time_str.replace('Z', '+00:00'))
                        last_bar_date = last_bar_time.astimezone(self.pst).date()

                        # Only load if from today
                        if last_bar_date == today:
                            symbol = row['symbol']
                            self.ema_state[symbol] = {
                                'ema_300': float(row['ema_300']) if row.get('ema_300') else None,
                                'close': float(row['close']) if row.get('close') else None,
                                'last_bar_time': last_bar_time,
                                'prev_close': float(row['second_last_close']) if row.get('second_last_close') else None,
                                'prev_ema': float(row['second_last_ema']) if row.get('second_last_ema') else None
                            }
                            loaded_count += 1
                    except (ValueError, KeyError) as e:
                        self.logger.debug(f"Skipping row due to parse error: {e}")
                        continue

            if loaded_count > 0:
                self.logger.info(f"Loaded EMA state for {loaded_count} symbols from CSV (today's data)")
            else:
                self.logger.info("CSV exists but contains no data from today - will fetch fresh seeds")
                self.ema_state.clear()

        except Exception as e:
            self.logger.error(f"Error loading EMA state from CSV: {e}")
            self.ema_state.clear()

    def _save_ema_state_to_csv(self):
        """Save current EMA state to CSV file."""
        if not self.ema_state:
            return

        try:
            scan_time = datetime.now(self.pst).isoformat()

            with open(self.ema_csv_path, 'w', newline='') as f:
                fieldnames = [
                    'scan_time', 'symbol', 'close', 'ema_300',
                    'second_last_close', 'second_last_ema',
                    'last_bar_time', 'last_above_ema', 'second_last_above_ema', 'passes_filter'
                ]
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()

                for symbol, state in self.ema_state.items():
                    last_close = state.get('close')
                    last_ema = state.get('ema_300')
                    second_last_close = state.get('prev_close')
                    second_last_ema = state.get('prev_ema')

                    last_above = (last_close > last_ema) if (last_close and last_ema) else False
                    second_last_above = (second_last_close > second_last_ema) if (
                                second_last_close and second_last_ema) else False
                    passes = last_above and second_last_above

                    writer.writerow({
                        'scan_time': scan_time,
                        'symbol': symbol,
                        'close': round(last_close, 4) if last_close else '',
                        'ema_300': round(last_ema, 4) if last_ema else '',
                        'second_last_close': round(second_last_close, 4) if second_last_close else '',
                        'second_last_ema': round(second_last_ema, 4) if second_last_ema else '',
                        'last_bar_time': state.get('last_bar_time').isoformat() if state.get('last_bar_time') else '',
                        'last_above_ema': last_above,
                        'second_last_above_ema': second_last_above,
                        'passes_filter': passes
                    })

            self.logger.debug(f"Saved EMA state for {len(self.ema_state)} symbols to CSV")

        except Exception as e:
            self.logger.error(f"Error saving EMA state to CSV: {e}")

    # -----------------------------------------------------------------------
    # Input File Reading
    # -----------------------------------------------------------------------

    def _read_input_tickers(self) -> List[str]:
        """
        Read tickers from input file.

        Returns:
            List of ticker symbols
        """
        if not self.input_file_path.exists():
            self.logger.error(f"Input file not found: {self.input_file_path}")
            return []

        tickers = []
        try:
            with open(self.input_file_path, 'r') as f:
                for line in f:
                    ticker = line.strip().upper()
                    if ticker and not ticker.startswith('#'):
                        tickers.append(ticker)

            self.logger.info(f"Read {len(tickers)} tickers from input file")

        except Exception as e:
            self.logger.error(f"Error reading input file: {e}")

        return tickers

    # -----------------------------------------------------------------------
    # EMA Calculation
    # -----------------------------------------------------------------------

    def _calculate_ema(self, close: float, prev_ema: float, period: int = 300) -> float:
        """
        Calculate EMA for a single bar.

        EMA = close * alpha + prev_ema * (1 - alpha)
        where alpha = 2 / (period + 1)

        Args:
            close: Current bar's close price
            prev_ema: Previous EMA value
            period: EMA period (default 300)

        Returns:
            New EMA value
        """
        alpha = 2.0 / (period + 1)
        return close * alpha + prev_ema * (1 - alpha)

    def _calculate_ema_from_bars(self, bars: List[Dict], seed_ema: float) -> tuple:
        """
        Calculate running EMA from a list of bars.

        Args:
            bars: List of bar dicts with 'c' (close) and 't' (timestamp)
            seed_ema: Starting EMA value

        Returns:
            Tuple of (final_ema, final_close, second_last_close, second_last_ema, last_bar_time)
            - final_ema: EMA after processing all bars
            - final_close: Close price of the last bar
            - second_last_close: Close price of the second-to-last bar (or None)
            - second_last_ema: EMA at the second-to-last bar (or None)
            - last_bar_time: Timestamp of the last bar
        """
        if not bars:
            return seed_ema, None, None, None, None

        current_ema = seed_ema
        last_close = None
        second_last_close = None
        second_last_ema = None
        last_bar_time = None

        # Sort bars by timestamp ascending
        sorted_bars = sorted(bars, key=lambda x: x.get('t', ''))

        for bar in sorted_bars:
            close = float(bar.get('c', 0))
            if close > 0:
                # Before updating, save current values as "second last"
                second_last_close = last_close
                second_last_ema = current_ema

                # Update EMA
                current_ema = self._calculate_ema(close, current_ema, self.ema_period)
                last_close = close

                # Parse timestamp
                ts = bar.get('t', '')
                if ts:
                    try:
                        last_bar_time = datetime.fromisoformat(ts.replace('Z', '+00:00'))
                    except ValueError:
                        pass

        return round(current_ema, 4), last_close, second_last_close, round(second_last_ema,
                                                                           4) if second_last_ema else None, last_bar_time

    # -----------------------------------------------------------------------
    # Alpaca Data Fetching
    # -----------------------------------------------------------------------

    async def _fetch_recent_bars(self, symbol: str, start_time: datetime) -> Optional[List[Dict]]:
        """
        Fetch recent 1-minute bars from Alpaca with retry.

        Args:
            symbol: Ticker symbol
            start_time: Start time for bars

        Returns:
            List of bars or None if failed
        """
        return await self._fetch_bars_with_retry(symbol, start_time)

    # -----------------------------------------------------------------------
    # Main Screening Logic
    # -----------------------------------------------------------------------

    async def _process_symbol(self, symbol: str, db_seeds: Dict[str, Dict]) -> Optional[Dict]:
        """
        Process a single symbol: fetch bars, calculate EMA, check filter.

        Filter: BOTH last two bars must close above EMA 300.

        Args:
            symbol: Ticker symbol
            db_seeds: Dict of EMA seeds from database

        Returns:
            Result dict or None if failed
        """
        try:
            # Determine seed EMA and start time
            if symbol in self.ema_state and self.ema_state[symbol].get('ema_300'):
                # Use state from previous scan (today)
                seed_ema = self.ema_state[symbol]['ema_300']
                last_bar_time = self.ema_state[symbol].get('last_bar_time')

                # Also get previous bar info for continuity check
                prev_close = self.ema_state[symbol].get('close')
                prev_ema = self.ema_state[symbol].get('prev_ema')  # EMA before last bar

                if last_bar_time:
                    # Fetch bars since last processed bar
                    start_time = last_bar_time + timedelta(seconds=1)
                else:
                    # Fallback: fetch last 15 minutes
                    start_time = datetime.now(self.pst) - timedelta(minutes=15)

            elif symbol in db_seeds:
                # Use seed from database (start of day)
                seed_ema = db_seeds[symbol]['ema_300']
                prev_close = None
                prev_ema = None
                # At market open, start from 6:30 AM PST
                today = datetime.now(self.pst).date()
                start_time = self.pst.localize(datetime.combine(today, time(6, 30)))

            else:
                # No seed available - skip this symbol
                self.logger.debug(f"{symbol}: No EMA seed available, skipping")
                return None

            # Fetch recent bars (now with retry)
            bars = await self._fetch_recent_bars(symbol, start_time)

            if not bars:
                # No new bars - keep existing state but can't confirm two-bar filter
                if symbol in self.ema_state:
                    state = self.ema_state[symbol]
                    # Without new bars, we can't confirm the two-bar condition
                    # Use previous state if available
                    last_passes = state.get('close', 0) > state.get('ema_300', 0)
                    second_last_passes = state.get('prev_close', 0) > state.get('prev_ema', 0) if state.get(
                        'prev_close') else False
                    passes_filter = last_passes and second_last_passes

                    return {
                        'symbol': symbol,
                        'close': state.get('close'),
                        'ema_300': state.get('ema_300'),
                        'second_last_close': state.get('prev_close'),
                        'second_last_ema': state.get('prev_ema'),
                        'passes_filter': passes_filter,
                        'bars_processed': 0
                    }
                return None

            # Calculate EMA from new bars (returns last two bars' data)
            final_ema, final_close, second_last_close, second_last_ema, last_bar_time = \
                self._calculate_ema_from_bars(bars, seed_ema)

            if final_close is None:
                self.logger.debug(f"{symbol}: No valid close prices in bars")
                return None

            # If we only got 1 new bar, use previous scan's last bar as "second last"
            if second_last_close is None and prev_close is not None:
                second_last_close = prev_close
                second_last_ema = prev_ema if prev_ema else seed_ema

            # Update state (store info for next scan's continuity)
            self.ema_state[symbol] = {
                'ema_300': final_ema,
                'close': final_close,
                'last_bar_time': last_bar_time,
                'prev_close': second_last_close,  # For next scan's continuity
                'prev_ema': second_last_ema
            }

            # Check filter: BOTH last two bars must close above their respective EMA
            last_bar_passes = final_close > final_ema
            second_last_passes = (second_last_close > second_last_ema) if (
                        second_last_close and second_last_ema) else False
            passes_filter = last_bar_passes and second_last_passes

            return {
                'symbol': symbol,
                'close': final_close,
                'ema_300': final_ema,
                'second_last_close': second_last_close,
                'second_last_ema': second_last_ema,
                'passes_filter': passes_filter,
                'last_bar_above_ema': last_bar_passes,
                'second_last_above_ema': second_last_passes,
                'bars_processed': len(bars)
            }

        except Exception as e:
            self.logger.error(f"Error processing {symbol}: {e}")
            return None

    async def scan_tickers(self) -> List[Dict]:
        """
        Main scan method: process all tickers from input file.
        Uses parallel processing for faster execution.

        Returns:
            List of result dicts for all processed tickers
        """
        import time as time_module
        scan_start = time_module.time()

        # Read input tickers
        tickers = self._read_input_tickers()
        if not tickers:
            self.logger.warning("No tickers to scan")
            return []

        # Check if we need fresh seeds from database (start of day)
        today = datetime.now(self.pst).date()
        need_db_seeds = (
                self._last_seed_date != today or
                not self.ema_state or
                self._is_market_open_window()
        )

        # Fetch seeds from database if needed
        db_seeds = {}
        if need_db_seeds:
            # Find tickers that need seeds
            tickers_needing_seeds = [t for t in tickers if t not in self.ema_state]
            if tickers_needing_seeds:
                db_seeds = self._fetch_ema_seeds_from_db(tickers_needing_seeds)
                self._last_seed_date = today

        # Process tickers in parallel batches
        results = await self._process_symbols_parallel(tickers, db_seeds, self.max_concurrent)

        # Filter successful results and passing tickers
        valid_results = [r for r in results if r is not None]
        passing_tickers = [r['symbol'] for r in valid_results if r['passes_filter']]

        # Save EMA state to CSV
        self._save_ema_state_to_csv()

        # Log summary with timing
        scan_duration = time_module.time() - scan_start
        self.logger.info(
            f"📊 Scan complete: {len(valid_results)}/{len(tickers)} processed, "
            f"{len(passing_tickers)} passing filter (close > EMA300) "
            f"[{scan_duration:.2f}s]"
        )

        return valid_results

    async def _process_symbols_parallel(
            self,
            symbols: List[str],
            db_seeds: Dict[str, Dict],
            max_concurrent: int = 20
    ) -> List[Optional[Dict]]:
        """
        Process multiple symbols in parallel with concurrency limit.

        Args:
            symbols: List of ticker symbols
            db_seeds: Dict of EMA seeds from database
            max_concurrent: Maximum concurrent API calls (default: 20)

        Returns:
            List of results (may contain None for failed symbols)
        """
        semaphore = asyncio.Semaphore(max_concurrent)

        async def process_with_semaphore(symbol: str) -> Optional[Dict]:
            async with semaphore:
                return await self._process_symbol(symbol, db_seeds)

        # Create tasks for all symbols
        tasks = [process_with_semaphore(symbol) for symbol in symbols]

        # Execute all tasks concurrently
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Handle exceptions
        processed_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                self.logger.error(f"Error processing {symbols[i]}: {result}")
                processed_results.append(None)
            else:
                processed_results.append(result)

        return processed_results

    def _is_market_open_window(self) -> bool:
        """Check if we're in the first 5 minutes after market open."""
        now = datetime.now(self.pst)
        market_open = now.replace(hour=6, minute=30, second=0, microsecond=0)
        return market_open <= now <= market_open + timedelta(minutes=5)

    # -----------------------------------------------------------------------
    # Output Methods
    # -----------------------------------------------------------------------

    async def _save_passing_tickers(self, tickers: List[str]):
        """
        Append passing tickers to output file.

        Args:
            tickers: List of ticker symbols that passed the filter
        """
        if not tickers:
            return

        try:
            # Create backup if file exists
            if self.ticker_file_path.exists():
                await self._create_backup()

                # Read existing tickers
                with open(self.ticker_file_path, 'r') as f:
                    existing_tickers = set(line.strip().upper() for line in f if line.strip())
            else:
                existing_tickers = set()

            # Filter to only new tickers
            new_tickers = [t for t in tickers if t.upper() not in existing_tickers]

            if new_tickers:
                # Append only new tickers
                with open(self.ticker_file_path, 'a') as f:
                    for ticker in new_tickers:
                        f.write(f"{ticker}\n")

                self.logger.info(f"✅ Appended {len(new_tickers)} NEW tickers to {self.ticker_file_path} "
                                 f"(skipped {len(tickers) - len(new_tickers)} duplicates)")
            else:
                self.logger.info(f"ℹ️ No new tickers to add (all {len(tickers)} already in file)")

            # Update current tickers set
            self.current_tickers.update(tickers)

        except Exception as e:
            self.logger.error(f"Failed to save tickers: {e}")

    async def _create_backup(self):
        """Create backup of current tickers file."""
        try:
            if not self.ticker_file_path.exists():
                return

            timestamp = datetime.now(self.pst).strftime('%Y%m%d_%H%M%S')
            backup_file = self.backup_dir / f"tickers_{timestamp}.txt"

            import shutil
            shutil.copy2(self.ticker_file_path, backup_file)

            self.logger.debug(f"Created backup: {backup_file}")

            # Cleanup old backups
            await self._cleanup_old_backups()

        except Exception as e:
            self.logger.error(f"Failed to create backup: {e}")

    async def _cleanup_old_backups(self, keep_count: int = 52):
        """Remove old backup files."""
        try:
            backup_files = sorted(
                self.backup_dir.glob("tickers_*.txt"),
                key=lambda x: x.stat().st_mtime,
                reverse=True
            )

            if len(backup_files) > keep_count:
                for old_file in backup_files[keep_count:]:
                    old_file.unlink()
                    self.logger.debug(f"Removed old backup: {old_file}")

        except Exception as e:
            self.logger.error(f"Failed to cleanup backups: {e}")

    # -----------------------------------------------------------------------
    # Main Download & Update
    # -----------------------------------------------------------------------

    async def download_and_update(self):
        """
        Main method to scan tickers and update output file.
        """
        try:
            self.logger.info(f"🔄 Starting EMA scan #{self.download_count + 1}")

            # Run scan
            results = await self.scan_tickers()

            if results:
                # Get passing tickers
                passing_tickers = [r['symbol'] for r in results if r['passes_filter']]

                # Save passing tickers
                await self._save_passing_tickers(passing_tickers)

                # Update tracking
                self.last_download_time = datetime.now(self.pst)
                self.download_count += 1

                # Log summary
                avg_ema = sum(r['ema_300'] for r in results) / len(results) if results else 0
                passing_pct = (len(passing_tickers) / len(results) * 100) if results else 0

                self.logger.info(
                    f"✅ Scan complete at {self.last_download_time.strftime('%H:%M:%S')} - "
                    f"{len(passing_tickers)}/{len(results)} passing ({passing_pct:.1f}%)"
                )

                return True
            else:
                self.logger.warning("No results from scan")
                return False

        except Exception as e:
            self.logger.error(f"Failed to scan and update: {e}")
            return False

    # -----------------------------------------------------------------------
    # Scheduling
    # -----------------------------------------------------------------------

    def get_next_download_time(self) -> datetime:
        """
        Calculate the next download time based on dynamic schedule:
        - First scan: 6:44 AM PST
        - 6:44 AM - 8:00 AM: Every 5 minutes (6:44, 6:49, 6:54, 6:59, 7:04, ..., 7:59)
        - 8:00 AM - 1:00 PM: Every 15 minutes (8:14, 8:29, 8:44, 8:59, 9:14, ...)

        Returns:
            Next download time in PST
        """
        now = datetime.now(self.pst)
        today = now.date()

        # Generate today's full schedule
        schedule = self._generate_daily_schedule(today)

        # Find next scheduled time
        for scheduled_time in schedule:
            if scheduled_time > now:
                return scheduled_time

        # If no more times today, get first time tomorrow
        tomorrow = today + timedelta(days=1)
        # Skip weekends
        while tomorrow.weekday() > 4:
            tomorrow += timedelta(days=1)

        tomorrow_schedule = self._generate_daily_schedule(tomorrow)
        if tomorrow_schedule:
            return tomorrow_schedule[0]

        # Fallback
        return self._get_next_market_open()

    def _generate_daily_schedule(self, date) -> List[datetime]:
        """
        Generate the full schedule for a given date.

        Schedule:
        - 6:44 AM - 7:59 AM: Every 5 minutes (6:44, 6:49, 6:54, ..., 7:54, 7:59)
        - 8:14 AM - 12:59 PM: Every 15 minutes (8:14, 8:29, 8:44, 8:59, ...)

        Args:
            date: Date to generate schedule for

        Returns:
            List of scheduled datetime objects
        """
        schedule = []

        # Skip weekends
        if date.weekday() > 4:
            return schedule

        # Phase 1: 5-minute intervals from 6:44 to 7:59
        # Starting at 6:44, then 6:49, 6:54, 6:59, 7:04, ..., 7:54, 7:59
        current = self.pst.localize(datetime.combine(date, time(6, 44)))
        phase1_end = self.pst.localize(datetime.combine(date, time(8, 0)))

        while current < phase1_end:
            schedule.append(current)
            current += timedelta(minutes=5)

        # Phase 2: 15-minute intervals from 8:14 to 12:59
        # 8:14, 8:29, 8:44, 8:59, 9:14, 9:29, ...
        phase2_minutes = [14, 29, 44, 59]

        for hour in range(8, 13):  # 8 AM to 12 PM
            for minute in phase2_minutes:
                t = self.pst.localize(datetime.combine(date, time(hour, minute)))
                schedule.append(t)

        return schedule

    def get_schedule_info(self) -> Dict:
        """
        Get information about today's schedule for debugging/display.

        Returns:
            Dict with schedule details
        """
        today = datetime.now(self.pst).date()
        schedule = self._generate_daily_schedule(today)

        phase1 = [t for t in schedule if t.hour < 8]
        phase2 = [t for t in schedule if t.hour >= 8]

        return {
            'date': str(today),
            'total_scans': len(schedule),
            'phase1_count': len(phase1),  # 5-min interval scans
            'phase2_count': len(phase2),  # 15-min interval scans
            'first_scan': schedule[0].strftime('%H:%M') if schedule else None,
            'last_scan': schedule[-1].strftime('%H:%M') if schedule else None,
            'phase1_times': [t.strftime('%H:%M') for t in phase1],
            'phase2_times': [t.strftime('%H:%M') for t in phase2]
        }

    def is_market_hours(self, dt: datetime = None) -> bool:
        """Check if given time is during market hours (6:30 AM - 1:00 PM PST)."""
        if dt is None:
            dt = datetime.now(self.pst)
        else:
            if dt.tzinfo is None:
                dt = self.pst.localize(dt)
            else:
                dt = dt.astimezone(self.pst)

        if dt.weekday() > 4:
            return False

        market_open = time(6, 30)
        market_close = time(13, 0)

        return market_open <= dt.time() <= market_close

    def _get_next_market_open(self) -> datetime:
        """Get the next market open time."""
        now = datetime.now(self.pst)

        next_open = now.replace(hour=6, minute=44, second=0, microsecond=0)

        if now.time() >= time(6, 44):
            next_open += timedelta(days=1)

        while next_open.weekday() > 4:
            next_open += timedelta(days=1)

        return next_open

    # -----------------------------------------------------------------------
    # Service Lifecycle
    # -----------------------------------------------------------------------

    async def start(self):
        """Start the screener service."""
        if self.is_running:
            self.logger.warning("Screener service already running")
            return

        self.logger.info("Starting IntraDay EMA Screener Service")

        if not self.session or self.session.closed:
            await self.initialize()

        self.is_running = True

        self.download_task = asyncio.create_task(self._download_loop())

        self.logger.info("✅ IntraDay EMA Screener Service started")

    async def stop(self):
        """Stop the screener service."""
        if not self.is_running:
            return

        self.logger.info("Stopping IntraDay EMA Screener Service")

        self.is_running = False

        if self.download_task and not self.download_task.done():
            self.download_task.cancel()
            try:
                await self.download_task
            except asyncio.CancelledError:
                pass

        await self.cleanup()

        self.logger.info("✅ IntraDay EMA Screener Service stopped")

    async def _download_loop(self):
        """Main download loop."""
        self.logger.info("Download loop started")

        while self.is_running:
            try:
                next_download = self.get_next_download_time()
                wait_seconds = (next_download - datetime.now(self.pst)).total_seconds()

                if wait_seconds > 0:
                    self.logger.info(
                        f"Next EMA scan at {next_download.strftime('%H:%M:%S PST')} "
                        f"(in {wait_seconds / 60:.1f} minutes)"
                    )

                    while wait_seconds > 0 and self.is_running:
                        await asyncio.sleep(min(60, wait_seconds))
                        wait_seconds -= 60

                if self.is_running and self.is_market_hours():
                    await self.download_and_update()

            except asyncio.CancelledError:
                self.logger.info("Download loop cancelled")
                break
            except Exception as e:
                self.logger.error(f"Error in download loop: {e}")
                await asyncio.sleep(60)

    # -----------------------------------------------------------------------
    # Status
    # -----------------------------------------------------------------------

    def get_status(self) -> Dict:
        """Get service status."""
        return {
            'running': self.is_running,
            'download_count': self.download_count,
            'last_download': self.last_download_time.isoformat() if self.last_download_time else None,
            'next_download': self.get_next_download_time().isoformat() if self.is_running else None,
            'current_tickers': len(self.current_tickers),
            'ema_state_count': len(self.ema_state),
            'market_hours': self.is_market_hours()
        }


# -----------------------------------------------------------------------
# Standalone execution
# -----------------------------------------------------------------------

async def main():
    """Main entry point for standalone execution."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s"
    )

    screener = IntraDayEMAScreenerService()

    try:
        await screener.start()

        # Run until interrupted
        while screener.is_running:
            await asyncio.sleep(1)

    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        await screener.stop()


if __name__ == "__main__":
    asyncio.run(main())