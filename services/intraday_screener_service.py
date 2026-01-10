#!/usr/bin/env python3
"""
IntraDay Screener Service
Downloads TradingView screener data every 14 minutes during market hours
Manages ticker list with automatic backup and cleanup
"""

import json
import asyncio
import logging
from datetime import datetime, timedelta, time
from pathlib import Path
import pytz
import aiohttp
import shutil
from typing import List, Dict, Optional, Set
import pandas as pd
import sys
import os
from typing import Set

class IntraDayScreenerService:
    """
    Service to download TradingView Intra-Day screener data
    and manage ticker list for the trading bot.
    """
    
    def __init__(self, 
                 ticker_file_path: str = "data/tickers.txt",
                 logger: Optional[logging.Logger] = None):
        """
        Initialize the IntraDay Screener Service.
        
        Args:
            ticker_file_path: Path to the tickers.txt file
            logger: Optional logger instance
        """
        self.master_list = "c:/source/datacollector/ticker_list.txt"
        self.ticker_file_path = Path(ticker_file_path)
        self.data_dir = self.ticker_file_path.parent
        self.backup_dir = self.data_dir / "ticker_backups"
        self.screener_data_dir = self.data_dir / "screener_data"
        
        # Create directories if they don't exist
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.backup_dir.mkdir(exist_ok=True)
        self.screener_data_dir.mkdir(exist_ok=True)
        
        # Logger
        self.logger = logger or logging.getLogger(__name__)
        
        # Pacific timezone for market hours
        self.pst = pytz.timezone('US/Pacific')
        
        # TradingView API endpoint
        self.scanner_url = "https://scanner.tradingview.com/america/scan"
        
        # Session for HTTP requests
        self.session = None
        self._last_run_slot: tuple[int, int] | None = None  # (hour, quarter)
        # Tracking
        self.last_download_time = None
        self.download_count = 0
        self.current_tickers: Set[str] = set()
        self.last_run_hour = None
        # State
        self.is_running = False
        self.download_task = None
        
    async def initialize(self):
        """Initialize the service (create session, etc.)"""
        if not self.session:
            timeout = aiohttp.ClientTimeout(total=30)
            self.session = aiohttp.ClientSession(
                timeout=timeout,
                headers={
                    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/141.0.0.0 Safari/537.36',
                    'Accept': 'application/json',
                    'Origin': 'https://www.tradingview.com',
                    'Referer': 'https://www.tradingview.com/'
                }
            )
        self.logger.info("IntraDay Screener Service initialized")
    
    async def cleanup(self):
        """Cleanup resources"""
        if self.session:
            await self.session.close()
            self.session = None
    
    def get_intraday_screener_payload(self) -> Dict:
        """
        Get the exact Intra-Day Screen configuration.
        This matches your TradingView screener exactly.
        """
        return {
            "columns": [
                "name", "description", "logoid", "exchange", "type",
                "close", "open", "high", "low", "volume",
                "change"
            ],
            "filter": [
                {"left": "close", "operation": "in_range", "right": [8, 80]},
                {"left": "average_volume_10d_calc", "operation": "greater", "right": 2000000},
                {"left": "ADR", "operation": "egreater", "right": 0.95},
                {"left": "EMA50|15", "operation": "less", "right": "close|15"}
            ],
            "filter2": {
                "operator": "and",
                "operands": [
                    {
                        "operation": {
                            "operator": "or",
                            "operands": [
                                {
                                    "operation": {
                                        "operator": "and",
                                        "operands": [
                                            {"expression": {"left": "type", "operation": "equal", "right": "stock"}},
                                            {"expression": {"left": "typespecs", "operation": "has", "right": ["common"]}}
                                        ]
                                    }
                                },
                                {
                                    "operation": {
                                        "operator": "and",
                                        "operands": [
                                            {"expression": {"left": "type", "operation": "equal", "right": "stock"}},
                                            {"expression": {"left": "typespecs", "operation": "has", "right": ["preferred"]}}
                                        ]
                                    }
                                },
                                {"operation": {"operator": "and", "operands": [{"expression": {"left": "type", "operation": "equal", "right": "dr"}}]}},
                                {
                                    "operation": {
                                        "operator": "and",
                                        "operands": [
                                            {"expression": {"left": "type", "operation": "equal", "right": "fund"}},
                                            {"expression": {"left": "typespecs", "operation": "has_none_of", "right": ["etf"]}}
                                        ]
                                    }
                                }
                            ]
                        }
                    },
                    {"expression": {"left": "typespecs", "operation": "has_none_of", "right": ["pre-ipo"]}}
                ]
            },
            "ignore_unknown_fields": False,
            "options": {"lang": "en"},
            "range": [0, 500],
            "sort": {"sortBy": "relative_volume_10d_calc", "sortOrder": "desc"},
            "markets": ["america"]
        }
    
    async def download_screener_data(self) -> Optional[pd.DataFrame]:
        """
        Download screener data from TradingView.
        
        Returns:
            DataFrame with screener data or None if failed
        """
        try:
            payload = self.get_intraday_screener_payload()
            
            self.logger.info("Downloading IntraDay screener data...")
            
            async with self.session.post(self.scanner_url, json=payload) as response:
                response.raise_for_status()
                data = await response.json()
            
            # Parse response
            if "data" in data and data["data"]:
                df = self._parse_response(data, payload["columns"])
                
                # Add metadata
                df['download_time'] = datetime.now(self.pst).isoformat()
                df['candle_15min'] = self._get_next_candle_time()
                
                self.logger.info(f"✅ Downloaded {len(df)} stocks from IntraDay screener")
                
                # Log summary
                self._log_summary(df)
                
                return df
            else:
                self.logger.warning("No data received from screener")
                return None
                
        except Exception as e:
            self.logger.error(f"Failed to download screener data: {e}")
            return None
    
    def _parse_response(self, data: Dict, columns: List[str]) -> pd.DataFrame:
        """Parse API response into DataFrame"""
        rows = []
        
        for item in data.get("data", []):
            row = {"ticker": item.get("s", "")}
            
            values = item.get("d", [])
            for i, col in enumerate(columns):
                if i < len(values):
                    row[col] = values[i]
            
            rows.append(row)
        
        return pd.DataFrame(rows)
    
    def _log_summary(self, df: pd.DataFrame):
        """Log summary statistics"""
        if df.empty:
            return
        
        try:
            # Basic stats
            avg_volume_ratio = df['relative_volume_10d_calc'].mean() if 'relative_volume_10d_calc' in df else 0
            avg_change = df['change'].mean() if 'change' in df else 0
            
            self.logger.info(f"📊 Screener Summary:")
            self.logger.info(f"   Total stocks: {len(df)}")
            self.logger.info(f"   Avg volume ratio: {avg_volume_ratio:.2f}x")
            self.logger.info(f"   Avg change: {avg_change:.2f}%")
            
            # Top movers
            # if 'change' in df.columns and len(df) > 0:
            #     top_gainers = df.nlargest(min(3, len(df)), 'change')
            #     if 'name' in top_gainers.columns:
            #         self.logger.info(f"   Top gainers: {', '.join(top_gainers['name'].tolist())}")
                
        except Exception as e:
            self.logger.debug(f"Failed to log summary: {e}")
    
    def _get_next_candle_time(self) -> str:
        """Get the next 15-minute candle close time"""
        now = datetime.now(self.pst)
        minute = now.minute
        
        # Next 15-min mark
        next_candle = ((minute // 15) + 1) * 15
        
        if next_candle >= 60:
            hour = (now.hour + 1) % 24
            next_candle = 0
        else:
            hour = now.hour
        
        return f"{hour:02d}:{next_candle:02d}"
    
    async def extract_and_save_tickers(self, df: pd.DataFrame) -> List[str]:
        """
        Extract tickers from DataFrame and save to tickers.txt.
        
        Args:
            df: DataFrame with screener data
            
        Returns:
            List of extracted tickers
        """
        if df is None or df.empty:
            self.logger.warning("No data to extract tickers from")
            return []
        
        # Extract tickers
        tickers = []
        if 'name' in df.columns:
            tickers = df['name'].tolist()
        elif 'ticker' in df.columns:
            tickers = df['ticker'].tolist()
        else:
            self.logger.error("No ticker column found in data")
            return []
        
        # Clean tickers (remove exchange prefix if present)
        cleaned_tickers = []
        for ticker in tickers:
            if ':' in ticker:
                ticker = ticker.split(':')[-1]
            cleaned_tickers.append(ticker.strip().upper())
        
        # Remove duplicates while preserving order
        seen = set()
        unique_tickers = []
        for ticker in cleaned_tickers:
            if ticker not in seen:
                seen.add(ticker)
                unique_tickers.append(ticker)
        
        self.logger.info(f"📝 Extracted {len(unique_tickers)} unique tickers")
        
        # Save tickers
        await self._save_tickers(unique_tickers)
        
        return unique_tickers
    
    async def _save_tickers(self, tickers: List[str]):
        """
        Save tickers to file with backup.
        
        Args:
            tickers: List of ticker symbols
        """
        try:
            # Create backup if file exists
            if self.ticker_file_path.exists():
                await self._create_backup()
            
            # Write new tickers
            with open(self.ticker_file_path, 'a') as f:
                for ticker in tickers:
                    f.write(f"{ticker}\n")
            
            self.logger.info(f"✅ Saved {len(tickers)} tickers to {self.ticker_file_path}")
            
            # Update current tickers set
            self.current_tickers = set(tickers)
            
        except Exception as e:
            self.logger.error(f"Failed to save tickers: {e}")
    
    async def _create_backup(self):
        """Create backup of current tickers file"""
        try:
            if not self.ticker_file_path.exists():
                return
            
            # Create backup filename with timestamp
            timestamp = datetime.now(self.pst).strftime('%Y%m%d_%H%M%S')
            backup_file = self.backup_dir / f"tickers_{timestamp}.txt"
            
            # Copy current file to backup
            shutil.copy2(self.ticker_file_path, backup_file)
            
            self.logger.debug(f"Created backup: {backup_file}")
            
            # Cleanup old backups (keep only last 100)
            await self._cleanup_old_backups()
            
        except Exception as e:
            self.logger.error(f"Failed to create backup: {e}")
    
    async def _cleanup_old_backups(self, keep_count: int = 26):
        """
        Remove old backup files, keeping only the most recent ones.
        
        Args:
            keep_count: Number of backup files to keep
        """
        try:
            # Get all backup files
            backup_files = sorted(
                self.backup_dir.glob("tickers_*.txt"),
                key=lambda x: x.stat().st_mtime,
                reverse=True
            )
            
            # Remove old files
            if len(backup_files) > keep_count:
                for old_file in backup_files[keep_count:]:
                    old_file.unlink()
                    self.logger.debug(f"Removed old backup: {old_file}")
                    
        except Exception as e:
            self.logger.error(f"Failed to cleanup backups: {e}")
    
    async def save_screener_data(self, df: pd.DataFrame):
        """
        Save full screener data for analysis.
        
        Args:
            df: DataFrame with screener data
        """
        if df is None or df.empty:
            return
        
        try:
            timestamp = datetime.now(self.pst).strftime('%Y%m%d_%H%M%S')
            
            # Save CSV
            csv_file = self.screener_data_dir / f"screener_{timestamp}.csv"
            df.to_csv(csv_file, index=False)
            
            # Save latest
            latest_file = self.screener_data_dir / "latest.csv"
            df.to_csv(latest_file, index=False)
            
            # Save JSON for detailed analysis
            json_file = self.screener_data_dir / f"screener_{timestamp}.json"
            data = {
                'timestamp': timestamp,
                'total_stocks': len(df),
                'data': df.to_dict('records')
            }
            with open(json_file, 'w') as f:
                json.dump(data, f, indent=2, default=str)
            
            self.logger.debug(f"Saved screener data: {csv_file}")
            
        except Exception as e:
            self.logger.error(f"Failed to save screener data: {e}")
    
    async def perform_custom_cleanup(self):
        """
        Perform custom cleanup after refreshing data.
        Override this method to add custom logic.
        """
        # This method can be overridden to add custom cleanup logic
        # For example: 
        # - Remove tickers from a blacklist
        # - Apply additional filters
        # - Send notifications
        # - Update other services
        
        self.logger.debug("Performing custom cleanup...")
        self.remove_duplicates_from_file(str(self.ticker_file_path))
        self.compare_ticker_files(self.master_list, str(self.ticker_file_path))
        self.remove_tickers_from_file(str(self.ticker_file_path), "data/missing_tickers.txt")
        # Example: Log ticker changes
        # if hasattr(self, '_previous_tickers'):
        #     added = self.current_tickers - self._previous_tickers
        #     removed = self._previous_tickers - self.current_tickers
        #
        #     if added:
        #         self.logger.info(f"➕ New tickers: {', '.join(sorted(added))}")
        #     if removed:
        #         self.logger.info(f"➖ Removed tickers: {', '.join(sorted(removed))}")
        #
        # self._previous_tickers = self.current_tickers.copy()

    def remove_duplicates_from_file(self, filename: str):
        """Remove duplicate tickers from the file and save unique tickers."""
        if not os.path.exists(filename):
            print(f"Error: File '{filename}' not found")
            return

        tickers = set()
        with open(filename, 'r', encoding='utf-8') as file:
            for line in file:
                ticker = line.strip().upper()
                if ticker:
                    tickers.add(ticker)

        with open(filename, 'w', encoding='utf-8') as file:
            for ticker in sorted(tickers):
                file.write(f"{ticker}\n")
    def read_ticker_file(self, filename: str) -> Set[str]:
        """Read ticker file and return set of tickers (uppercase, stripped)."""
        if not os.path.exists(filename):
            print(f"Error: File '{filename}' not found")
            sys.exit(1)

        tickers = set()
        try:
            with open(filename, 'r', encoding='utf-8') as file:
                for line in file:
                    ticker = line.strip().upper()
                    if ticker:  # Skip empty lines
                        tickers.add(ticker)
        except Exception as e:
            print(f"Error reading file '{filename}': {e}")
            sys.exit(1)

        return tickers

    def compare_ticker_files(self, file1: str, file2: str):
        """Compare two ticker files and show what's missing from file1."""
        print(f"Comparing ticker files:")
        print(f"File 1: {file1}")
        print(f"File 2: {file2}")
        print("-" * 50)

        # Read both files
        tickers_file1 = self.read_ticker_file(file1)
        tickers_file2 = self.read_ticker_file(file2)

        # Find missing tickers (present in file2 but not in file1)
        missing_from_file1 = tickers_file2 - tickers_file1

        # Print summary
        print(f"Tickers in {file1}: {len(tickers_file1)}")
        print(f"Tickers in {file2}: {len(tickers_file2)}")
        print(f"Missing from {file1}: {len(missing_from_file1)}")
        print("-" * 50)

        # Print missing tickers
        if missing_from_file1:
            print("Tickers missing from first file:")
            sorted_missing = sorted(list(missing_from_file1))
            for ticker in sorted_missing:
                print(f"  {ticker}")

            # Optionally save missing tickers to file
            output_file = "data/missing_tickers.txt"
            with open(output_file, 'w') as f:
                for ticker in sorted_missing:
                    f.write(f"{ticker}\n")
            print(f"\nMissing tickers saved to: {output_file}")
        else:
            print("No tickers are missing from the first file.")

        # Show common tickers count
        common_tickers = tickers_file1 & tickers_file2
        print(f"Common tickers: {len(common_tickers)}")

    def remove_tickers_from_file(self, target_file: str, remove_file: str):
        """Remove tickers found in remove_file from target_file and save the result."""
        if not os.path.exists(target_file):
            print(f"Error: File '{target_file}' not found")
            return
        if not os.path.exists(remove_file):
            print(f"Error: File '{remove_file}' not found")
            return

        # Read tickers to remove
        with open(remove_file, 'r', encoding='utf-8') as f:
            remove_tickers = {line.strip().upper() for line in f if line.strip()}

        # Read target tickers
        with open(target_file, 'r', encoding='utf-8') as f:
            target_tickers = {line.strip().upper() for line in f if line.strip()}

        # Remove tickers
        updated_tickers = target_tickers - remove_tickers

        # Save updated tickers back to target_file
        with open(target_file, 'w', encoding='utf-8') as f:
            for ticker in sorted(updated_tickers):
                f.write(f"{ticker}\n")

    async def download_and_update(self):
        """
        Main method to download screener data and update tickers.
        """
        try:
            self.logger.info(f"🔄 Starting screener download #{self.download_count + 1}")
            
            # Download data
            df = await self.download_screener_data()
            
            if df is not None and not df.empty:
                # Save full screener data
                await self.save_screener_data(df)
                
                # Extract and save tickers
                tickers = await self.extract_and_save_tickers(df)
                
                # Perform custom cleanup
                await self.perform_custom_cleanup()
                
                # Update tracking
                self.last_download_time = datetime.now(self.pst)
                self.download_count += 1
                
                self.logger.info(
                    f"✅ Screener update complete - "
                    f"{len(tickers)} tickers saved at {self.last_download_time.strftime('%H:%M:%S')}"
                )
                
                return True
            else:
                self.logger.warning("No data received from screener")
                return False
                
        except Exception as e:
            self.logger.error(f"Failed to download and update: {e}")
            return False
    
    def get_next_download_time(self) -> datetime:
        """
        Calculate the next download time (14, 29, 44, 59 minutes past the hour).
        
        Returns:
            Next download time in PST
        """
        now = datetime.now(self.pst)
        
        # Download times: 14, 29, 44, 59 minutes past the hour
        download_minutes = [14, 29, 44, 59]
        
        # Find next download minute
        current_minute = now.minute
        next_minute = None
        
        for minute in download_minutes:
            if current_minute < minute:
                next_minute = minute
                next_hour = now.hour
                break
        
        if next_minute is None:
            # Move to next hour
            next_minute = download_minutes[0]
            next_hour = now.hour + 1
        
        # Create next download time
        next_time = now.replace(
            hour=next_hour % 24,
            minute=next_minute,
            second=0,
            microsecond=0
        )
        
        # If time has passed or it's next day, adjust
        if next_time <= now:
            next_time += timedelta(hours=1)
        
        # Check if in market hours
        if not self._is_market_hours(next_time):
            # Find next market open
            next_time = self._get_next_market_open()
            # Adjust to next download minute after open
            for minute in download_minutes:
                if next_time.minute < minute:
                    next_time = next_time.replace(minute=minute)
                    break
        
        return next_time
    
    def _is_market_hours(self, dt: datetime = None) -> bool:
        """
        Check if given time is during market hours.
        
        Args:
            dt: Datetime to check (default: now)
            
        Returns:
            True if in market hours
        """
        if dt is None:
            dt = datetime.now(self.pst)
        else:
            # Ensure datetime is in PST
            if dt.tzinfo is None:
                dt = self.pst.localize(dt)
            else:
                dt = dt.astimezone(self.pst)
        
        # Skip weekends
        if dt.weekday() > 4:
            return False
        
        # Market hours: 6:30 AM - 1:00 PM PST
        market_open = time(6, 30)
        market_close = time(13, 0)
        
        return market_open <= dt.time() <= market_close
    
    def _get_next_market_open(self) -> datetime:
        """Get the next market open time"""
        now = datetime.now(self.pst)
        
        # Start with tomorrow at 6:30 AM
        next_open = now.replace(hour=6, minute=30, second=0, microsecond=0)
        next_open += timedelta(days=1)
        
        # Skip weekends
        while next_open.weekday() > 4:
            next_open += timedelta(days=1)
        
        # If today is a weekday and before market open, use today
        if now.weekday() <= 4 and now.time() < time(6, 30):
            next_open = now.replace(hour=6, minute=30, second=0, microsecond=0)
        
        return next_open
    
    async def start(self):
        """Start the screener service"""
        if self.is_running:
            self.logger.warning("Screener service already running")
            return
        
        self.logger.info("Starting IntraDay Screener Service")
        
        # Initialize if needed
        if not self.session:
            await self.initialize()
        
        self.is_running = True
        
        # Start download loop
        self.download_task = asyncio.create_task(self._download_loop())
        
        self.logger.info("✅ IntraDay Screener Service started")
    
    async def stop(self):
        """Stop the screener service"""
        if not self.is_running:
            return
        
        self.logger.info("Stopping IntraDay Screener Service")
        
        self.is_running = False
        
        # Cancel download task
        if self.download_task and not self.download_task.done():
            self.download_task.cancel()
            try:
                await self.download_task
            except asyncio.CancelledError:
                pass
        
        # Cleanup
        await self.cleanup()
        
        self.logger.info("✅ IntraDay Screener Service stopped")
    
    async def _download_loop(self):
        """Main download loop"""
        self.logger.info("Download loop started")
        
        while self.is_running:
            try:
                # Calculate next download time
                next_download = self.get_next_download_time()
                wait_seconds = (next_download - datetime.now(self.pst)).total_seconds()
                
                if wait_seconds > 0:
                    self.logger.info(
                        f"Next screener download at {next_download.strftime('%H:%M:%S PST')} "
                        f"(in {wait_seconds/60:.1f} minutes)"
                    )
                    
                    # Wait with periodic checks
                    while wait_seconds > 0 and self.is_running:
                        await asyncio.sleep(min(60, wait_seconds))
                        wait_seconds -= 60
                
                # Perform download if still running and in market hours
                if self.is_running and self._is_market_hours():
                    await self.download_and_update()
                
            except asyncio.CancelledError:
                self.logger.info("Download loop cancelled")
                break
            except Exception as e:
                self.logger.error(f"Error in download loop: {e}")
                # Wait a bit before retrying
                await asyncio.sleep(60)

    async def check_and_run_half_past( self,
            start_hour: int = 6,
            end_hour: int = 12
    ):
        """
        Checks current time; if it's HH:30 between start_hour and end_hour
        and hasn't run for that hour yet, runs the task coroutine.
        Otherwise, returns immediately.
        """

        # tz = ZoneInfo(tz_name) if (tz_name and ZoneInfo) else None
        # now = datetime.now(tz) if tz else datetime.now()
        now = datetime.now(self.pst)

        # Check if within allowed window
        if not (start_hour <= now.hour <= end_hour):
            return  # outside time window → skip

        # Check if it's exactly :30 (± 1 minute grace)
        if now.minute == 30 and self.last_run_hour != now.hour:
            _last_run_hour = now.hour
            await self.download_and_update()
        else:
            # Not the right minute or already ran this hour
            return

    async def check_and_run_quarter_hour(
            self,
            start_hour: int = 6,
            end_hour: int = 12
    ):
        """
        Checks current time; if it's a 15-minute boundary (HH:00, HH:15, HH:30, HH:45)
        between start_hour and end_hour and hasn't run for that slot yet, runs the task.
        Otherwise, returns immediately.
        """
        now = datetime.now(self.pst)

        # Check if within allowed window
        if not (start_hour <= now.hour <= end_hour):
            return

        # Check if it's a 15-minute boundary (± 1 minute grace)
        quarter = now.minute // 15  # 0, 1, 2, or 3
        is_quarter_boundary = now.minute % 15 <= 1  # :00/:01, :15/:16, :30/:31, :45/:46

        if not is_quarter_boundary:
            return

        # Create a unique slot identifier for this 15-min window
        current_slot = (now.hour, quarter)

        if self._last_run_slot != current_slot:
            self._last_run_slot = current_slot
            await self.download_and_update()

    def get_status(self) -> Dict:
        """Get service status"""
        return {
            'running': self.is_running,
            'download_count': self.download_count,
            'last_download': self.last_download_time.isoformat() if self.last_download_time else None,
            'next_download': self.get_next_download_time().isoformat() if self.is_running else None,
            'current_tickers': len(self.current_tickers),
            'market_hours': self._is_market_hours()
        }
