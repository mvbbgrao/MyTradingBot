#!/usr/bin/env python3
"""
IntraDay Screener Input Generator Service
Downloads TradingView screener data at 6:35 AM PST to generate input_to_screener.txt
This runs BEFORE the EMA screener (which starts at 6:44 AM)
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


class IntraDayScreenerInputGeneratorService:
    """
    Service to download TradingView Intra-Day screener data
    and generate input_to_screener.txt for the EMA screener.
    
    Schedule: Runs once at 6:35 AM PST (before EMA screener starts at 6:44 AM)
    """
    
    def __init__(self, 
                 ticker_file_path: str = "data/input_to_screener.txt",
                 master_list_path: str = "c:/source/datacollector/ticker_list.txt",
                 logger: Optional[logging.Logger] = None):
        """
        Initialize the IntraDay Screener Input Generator Service.
        
        Args:
            ticker_file_path: Path to output file (input_to_screener.txt)
            master_list_path: Path to master ticker list for validation
            logger: Optional logger instance
        """
        self.master_list = master_list_path
        self.ticker_file_path = Path(ticker_file_path)
        self.data_dir = self.ticker_file_path.parent 
        
        # Create directories if they don't exist
        self.data_dir.mkdir(parents=True, exist_ok=True)  
        
        # Logger
        self.logger = logger or logging.getLogger(__name__)
        
        # Pacific timezone for market hours
        self.pst = pytz.timezone('US/Pacific')
        
        # TradingView API endpoint
        self.scanner_url = "https://scanner.tradingview.com/america/scan"
        
        # Session for HTTP requests
        self.session = None
        
        # Tracking
        self.last_download_time = None
        self.download_count = 0
        self.current_tickers: Set[str] = set()
        self._last_run_date: Optional[datetime] = None  # Track last run date
        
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
        self.logger.info("IntraDay Screener Input Generator Service initialized")
    
    async def cleanup(self):
        """Cleanup resources"""
        if self.session:
            await self.session.close()
            self.session = None
    
    def get_intraday_screener_payload(self) -> Dict:
        """
        Get the exact Intra-Day Screen configuration.
        Filters:
        - Price: $8 - $80
        - Avg Volume (10d): > 2,000,000
        - ADR: >= 0.95%
        - Stock types: common, preferred, DR, non-ETF funds
        - Excludes: pre-IPO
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
                {"left": "ADR", "operation": "egreater", "right": 0.95}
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
            
            self.logger.info("Downloading IntraDay screener data from TradingView...")
            
            async with self.session.post(self.scanner_url, json=payload) as response:
                response.raise_for_status()
                data = await response.json()
            
            # Parse response
            if "data" in data and data["data"]:
                df = self._parse_response(data, payload["columns"])
                
                # Add metadata
                df['download_time'] = datetime.now(self.pst).isoformat()
                
                self.logger.info(f"✅ Downloaded {len(df)} stocks from TradingView screener")
                
                # Log summary
                self._log_summary(df)
                
                return df
            else:
                self.logger.warning("No data received from TradingView screener")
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
            avg_change = df['change'].mean() if 'change' in df else 0
            
            self.logger.info(f"📊 Screener Summary:")
            self.logger.info(f"   Total stocks: {len(df)}")
            self.logger.info(f"   Avg change: {avg_change:.2f}%")
                
        except Exception as e:
            self.logger.debug(f"Failed to log summary: {e}")
    
    async def extract_and_save_tickers(self, df: pd.DataFrame) -> List[str]:
        """
        Extract tickers from DataFrame and save to input_to_screener.txt.
        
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
            if ':' in str(ticker):
                ticker = str(ticker).split(':')[-1]
            cleaned_tickers.append(str(ticker).strip().upper())
        
        # Remove duplicates while preserving order
        seen = set()
        unique_tickers = []
        for ticker in cleaned_tickers:
            if ticker and ticker not in seen:
                seen.add(ticker)
                unique_tickers.append(ticker)
        
        self.logger.info(f"📝 Extracted {len(unique_tickers)} unique tickers")
        
        # Save tickers
        await self._save_tickers(unique_tickers)
        
        return unique_tickers
    
    async def _save_tickers(self, tickers: List[str]):
        """
        Save tickers to file (overwrites existing file).
        
        Args:
            tickers: List of ticker symbols
        """
        try: 
            # Write tickers (overwrite mode for fresh start each day)
            with open(self.ticker_file_path, 'w') as f:
                for ticker in tickers:
                    f.write(f"{ticker}\n")
            
            self.logger.info(f"✅ Saved {len(tickers)} tickers to {self.ticker_file_path}")
            
            # Update current tickers set
            self.current_tickers = set(tickers)
            
            # Perform cleanup (remove tickers not in master list)
            await self.perform_custom_cleanup()
            
        except Exception as e:
            self.logger.error(f"Failed to save tickers: {e}")

    async def perform_custom_cleanup(self):
        """
        Perform custom cleanup after saving data.
        - Remove duplicates
        - Compare with master list
        - Remove tickers not in master list
        """
        self.logger.debug("Performing custom cleanup...")
        
        self.remove_duplicates_from_file(str(self.ticker_file_path))
        
        if os.path.exists(self.master_list):
            self.compare_ticker_files(self.master_list, str(self.ticker_file_path))
            
            missing_file = self.data_dir / "missing_tickers.txt"
            if missing_file.exists():
                self.remove_tickers_from_file(str(self.ticker_file_path), str(missing_file))
        else:
            self.logger.warning(f"Master list not found: {self.master_list}")

    def remove_duplicates_from_file(self, filename: str):
        """Remove duplicate tickers from the file and save unique tickers."""
        if not os.path.exists(filename):
            self.logger.error(f"File '{filename}' not found")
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
        
        self.logger.debug(f"Removed duplicates, {len(tickers)} unique tickers remain")

    def read_ticker_file(self, filename: str) -> Set[str]:
        """Read ticker file and return set of tickers (uppercase, stripped)."""
        if not os.path.exists(filename):
            self.logger.error(f"File '{filename}' not found")
            return set()

        tickers = set()
        try:
            with open(filename, 'r', encoding='utf-8') as file:
                for line in file:
                    ticker = line.strip().upper()
                    if ticker:
                        tickers.add(ticker)
        except Exception as e:
            self.logger.error(f"Error reading file '{filename}': {e}")

        return tickers

    def compare_ticker_files(self, file1: str, file2: str):
        """Compare two ticker files and identify tickers missing from master list."""
        self.logger.debug(f"Comparing {file2} against master list {file1}")

        # Read both files
        tickers_file1 = self.read_ticker_file(file1)
        tickers_file2 = self.read_ticker_file(file2)

        if not tickers_file1:
            self.logger.warning("Master list is empty or not found")
            return

        # Find missing tickers (present in file2 but not in file1/master)
        missing_from_master = tickers_file2 - tickers_file1

        self.logger.info(f"📋 Ticker comparison:")
        self.logger.info(f"   Master list: {len(tickers_file1)} tickers")
        self.logger.info(f"   Screener result: {len(tickers_file2)} tickers")
        self.logger.info(f"   Not in master: {len(missing_from_master)} tickers")

        # Save missing tickers to file
        if missing_from_master:
            output_file = self.data_dir / "missing_tickers.txt"
            with open(output_file, 'w') as f:
                for ticker in sorted(missing_from_master):
                    f.write(f"{ticker}\n")
            self.logger.debug(f"Missing tickers saved to: {output_file}")

        # Show common tickers count
        common_tickers = tickers_file1 & tickers_file2
        self.logger.info(f"   Common (valid): {len(common_tickers)} tickers")

    def remove_tickers_from_file(self, target_file: str, remove_file: str):
        """Remove tickers found in remove_file from target_file."""
        if not os.path.exists(target_file):
            self.logger.error(f"File '{target_file}' not found")
            return
        if not os.path.exists(remove_file):
            self.logger.debug(f"Remove file '{remove_file}' not found, skipping")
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
        
        self.logger.info(f"✅ Removed {len(remove_tickers)} tickers not in master list, "
                        f"{len(updated_tickers)} tickers remain")

    # -----------------------------------------------------------------------
    # Main Download & Update
    # -----------------------------------------------------------------------
    
    async def download_and_update(self) -> bool:
        """
        Main method to download screener data and generate input_to_screener.txt.
        
        Returns:
            True if successful, False otherwise
        """
        try:
            self.logger.info(f"🔄 Starting TradingView screener download...")
            
            # Download data
            df = await self.download_screener_data()
            
            if df is not None and not df.empty:
                # Extract and save tickers
                tickers = await self.extract_and_save_tickers(df)
                
                # Update tracking
                self.last_download_time = datetime.now(self.pst)
                self.download_count += 1
                self._last_run_date = self.last_download_time.date()
                
                self.logger.info(
                    f"✅ Input file generated at {self.last_download_time.strftime('%H:%M:%S')} - "
                    f"{len(tickers)} tickers ready for EMA screener"
                )
                
                return True
            else:
                self.logger.warning("No data received from TradingView screener")
                return False
                
        except Exception as e:
            self.logger.error(f"Failed to download and update: {e}")
            return False

    # -----------------------------------------------------------------------
    # Scheduling
    # -----------------------------------------------------------------------
    
    def get_next_download_time(self) -> datetime:
        """
        Calculate the next download time (6:35 AM PST daily).
        
        Returns:
            Next download time in PST
        """
        now = datetime.now(self.pst)
        today = now.date()
        
        # Scheduled time: 6:35 AM PST
        scheduled_time = self.pst.localize(
            datetime.combine(today, time(6, 35, 0))
        )
        
        # If we've passed 6:35 AM today, schedule for tomorrow
        if now >= scheduled_time:
            tomorrow = today + timedelta(days=1)
            scheduled_time = self.pst.localize(
                datetime.combine(tomorrow, time(6, 35, 0))
            )
        
        # Skip weekends
        while scheduled_time.weekday() > 4:
            scheduled_time += timedelta(days=1)
        
        return scheduled_time
    
    def _is_market_day(self, dt: datetime = None) -> bool:
        """Check if given date is a market day (weekday)."""
        if dt is None:
            dt = datetime.now(self.pst)
        return dt.weekday() <= 4
    
    def _should_run_today(self) -> bool:
        """Check if we should run today (haven't run yet today)."""
        today = datetime.now(self.pst).date()
        return self._last_run_date != today

    # -----------------------------------------------------------------------
    # Service Lifecycle
    # -----------------------------------------------------------------------
    
    async def start(self):
        """Start the input generator service."""
        if self.is_running:
            self.logger.warning("Input generator service already running")
            return
        
        self.logger.info("Starting IntraDay Screener Input Generator Service")
        
        if not self.session:
            await self.initialize()
        
        self.is_running = True
        
        self.download_task = asyncio.create_task(self._download_loop())
        
        self.logger.info("✅ IntraDay Screener Input Generator Service started")
    
    async def stop(self):
        """Stop the input generator service."""
        if not self.is_running:
            return
        
        self.logger.info("Stopping IntraDay Screener Input Generator Service")
        
        self.is_running = False
        
        if self.download_task and not self.download_task.done():
            self.download_task.cancel()
            try:
                await self.download_task
            except asyncio.CancelledError:
                pass
        
        await self.cleanup()
        
        self.logger.info("✅ IntraDay Screener Input Generator Service stopped")
    
    async def _download_loop(self):
        """Main download loop - runs once daily at 6:35 AM PST."""
        self.logger.info("Input generator download loop started")
        
        while self.is_running:
            try:
                # Get next scheduled time
                next_download = self.get_next_download_time()
                now = datetime.now(self.pst)
                
                sleep_seconds = (next_download - now).total_seconds()
                
                if sleep_seconds > 0:
                    self.logger.info(
                        f"📅 Next input file generation at {next_download.strftime('%Y-%m-%d %H:%M:%S %Z')} "
                        f"(in {sleep_seconds/3600:.1f} hours)"
                    )
                    
                    # Wait with periodic checks
                    while sleep_seconds > 0 and self.is_running:
                        await asyncio.sleep(min(60, sleep_seconds))
                        sleep_seconds -= 60
                
                # Run download if still running and it's a market day
                if self.is_running and self._is_market_day() and self._should_run_today():
                    await self.download_and_update()
                
            except asyncio.CancelledError:
                self.logger.info("Input generator loop cancelled")
                break
            except Exception as e:
                self.logger.error(f"Error in input generator loop: {e}")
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
            'next_download': self.get_next_download_time().isoformat(),
            'current_tickers': len(self.current_tickers),
            'output_file': str(self.ticker_file_path)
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
    
    generator = IntraDayScreenerInputGeneratorService()
    
    try:
        await generator.initialize()
        
        # Run once immediately for testing
        await generator.download_and_update()
        
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        await generator.cleanup()


if __name__ == "__main__":
    asyncio.run(main())
