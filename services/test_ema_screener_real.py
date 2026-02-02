#!/usr/bin/env python3
"""
Test script for IntraDayEMAScreenerService
Tests with real data for symbol AA (Alcoa Corporation)

Run this script to verify:
1. Database connection and EMA seed fetching
2. Alpaca API connection and bar fetching
3. EMA calculation logic
4. End-to-end screening flow

Usage:
    python test_ema_screener_real.py

To test at a specific time, modify TEST_TIME below.
"""

import asyncio
import aiohttp
import psycopg2
from psycopg2.extras import RealDictCursor
from datetime import datetime, timedelta, time as dt_time
import pytz
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# -----------------------------------------------------------------------
# Configuration - Update these or use environment variables
# -----------------------------------------------------------------------

# Try to import from config, fallback to environment variables
try:
    from config.settings import DATABASE_PATH, API_KEY, API_SECRET, BASE_URL

    print("✅ Loaded config from config.settings")
except ImportError:
    DATABASE_PATH = os.getenv("MARKET_DATA_PG_DSN",
                              "dbname=market_data user=postgres password=admin host=localhost port=5432")
    API_KEY = os.getenv("APCA_API_KEY_ID", "")
    API_SECRET = os.getenv("APCA_API_SECRET_KEY", "")
    BASE_URL = os.getenv("APCA_API_BASE_URL", "https://data.alpaca.markets/v2")
    print("✅ Loaded config from environment variables")

# Test symbol
TEST_SYMBOL = "CPRT"
EMA_PERIOD = 300

# Timezone
PST = pytz.timezone('US/Pacific')
UTC = pytz.UTC

# -----------------------------------------------------------------------
# TEST TIME CONFIGURATION
# -----------------------------------------------------------------------
# Set to None to use current time, or specify a historical time to test
#
# Examples:
#   TEST_TIME = None                                    # Use current time
#   TEST_TIME = datetime(2025, 1, 23, 6, 44)           # Today at 6:44 AM PST
#   TEST_TIME = datetime(2025, 1, 22, 10, 30)          # Yesterday at 10:30 AM PST
#
# The script will fetch bars from (TEST_TIME - 15 min) to TEST_TIME

TEST_TIME = datetime(2026, 1, 23, 7, 44)  # <-- Change this to test specific time


# TEST_TIME = None  # <-- Uncomment this to use current time

# -----------------------------------------------------------------------
# Database Functions
# -----------------------------------------------------------------------

def test_database_connection():
    """Test PostgreSQL connection."""
    print("\n" + "=" * 60)
    print("TEST 1: Database Connection")
    print("=" * 60)

    try:
        conn = psycopg2.connect(DATABASE_PATH)
        cur = conn.cursor()
        cur.execute("SELECT version();")
        version = cur.fetchone()[0]
        print(f"✅ Connected to PostgreSQL")
        print(f"   Version: {version[:50]}...")
        cur.close()
        conn.close()
        return True
    except Exception as e:
        print(f"❌ Database connection failed: {e}")
        return False


def fetch_ema_seed_from_db(symbol: str, as_of_date: datetime = None):
    """
    Fetch EMA 300 seed from ema_1min_daily table.

    Args:
        symbol: Stock symbol
        as_of_date: Get seed as of this date (for historical testing)
                   If None, gets the most recent available
    """
    print("\n" + "=" * 60)
    print(f"TEST 2: Fetch EMA Seed for {symbol}")
    print("=" * 60)

    try:
        conn = psycopg2.connect(DATABASE_PATH)
        cur = conn.cursor(cursor_factory=RealDictCursor)

        # First, check if table exists
        cur.execute("""
                    SELECT EXISTS (SELECT
                                   FROM information_schema.tables
                                   WHERE table_name = 'ema_1min_daily');
                    """)
        table_exists = cur.fetchone()['exists']

        if not table_exists:
            print(f"⚠️  Table 'ema_1min_daily' does not exist")
            print("   You need to run the data collector first to populate this table")
            cur.close()
            conn.close()
            return None

        # Determine the date to fetch seed for
        if as_of_date:
            # For historical testing: get seed from the day BEFORE as_of_date
            seed_date = as_of_date.date() - timedelta(days=1)
            print(f"   Testing as of: {as_of_date.strftime('%Y-%m-%d %H:%M %Z')}")
            print(f"   Looking for seed from: {seed_date} (previous trading day)")

            cur.execute("""
                        SELECT symbol, session_date, ema_300, session_close, bar_count
                        FROM ema_1min_daily
                        WHERE symbol = %s
                          AND ema_300 IS NOT NULL
                          AND session_date <= %s
                        ORDER BY session_date DESC LIMIT 5
                        """, (symbol, seed_date))
        else:
            # For live: get most recent
            cur.execute("""
                        SELECT symbol, session_date, ema_300, session_close, bar_count
                        FROM ema_1min_daily
                        WHERE symbol = %s
                          AND ema_300 IS NOT NULL
                        ORDER BY session_date DESC LIMIT 5
                        """, (symbol,))

        rows = cur.fetchall()

        if rows:
            print(f"✅ Found {len(rows)} EMA records for {symbol}")
            print(f"\n   Recent EMA 300 values:")
            print(f"   {'Date':<12} {'EMA 300':>12} {'Close':>12} {'Bars':>6}")
            print(f"   {'-' * 12} {'-' * 12} {'-' * 12} {'-' * 6}")

            for row in rows:
                print(
                    f"   {str(row['session_date']):<12} {row['ema_300']:>12.4f} {row['session_close']:>12.4f} {row['bar_count']:>6}")

            # Return most recent
            latest = rows[0]
            print(f"\n   📌 Using seed EMA 300: {latest['ema_300']} from {latest['session_date']}")

            cur.close()
            conn.close()
            return {
                'ema_300': float(latest['ema_300']),
                'session_date': latest['session_date'],
                'session_close': float(latest['session_close'])
            }
        else:
            print(f"⚠️  No EMA 300 data found for {symbol}")
            cur.close()
            conn.close()
            return None

    except Exception as e:
        print(f"❌ Error fetching EMA seed: {e}")
        return None


# -----------------------------------------------------------------------
# Alpaca Functions
# -----------------------------------------------------------------------

async def test_alpaca_connection():
    """Test Alpaca API connection."""
    print("\n" + "=" * 60)
    print("TEST 3: Alpaca API Connection")
    print("=" * 60)

    if not API_KEY or not API_SECRET:
        print("❌ Alpaca credentials not set")
        print("   Set APCA_API_KEY_ID and APCA_API_SECRET_KEY environment variables")
        return False

    headers = {
        "APCA-API-KEY-ID": API_KEY,
        "APCA-API-SECRET-KEY": API_SECRET
    }

    try:
        async with aiohttp.ClientSession() as session:
            # Test with account endpoint (trading API) or use data API
            url = f"{BASE_URL}/stocks/{TEST_SYMBOL}/quotes/latest"

            async with session.get(url, headers=headers) as response:
                if response.status == 200:
                    data = await response.json()
                    print(f"✅ Alpaca API connected")
                    print(f"   Base URL: {BASE_URL}")
                    if 'quote' in data:
                        quote = data['quote']
                        print(f"   Latest quote for {TEST_SYMBOL}:")
                        print(f"     Bid: ${quote.get('bp', 'N/A')}")
                        print(f"     Ask: ${quote.get('ap', 'N/A')}")
                    return True
                else:
                    print(f"❌ Alpaca API returned status {response.status}")
                    text = await response.text()
                    print(f"   Response: {text[:200]}")
                    return False

    except Exception as e:
        print(f"❌ Alpaca connection failed: {e}")
        return False


async def fetch_1min_bars(symbol: str, end_time: datetime = None, minutes_back: int = 15):
    """
    Fetch 1-minute bars from Alpaca for a specific time window.

    Args:
        symbol: Stock symbol
        end_time: End time for bars (default: now). Use this for historical testing.
        minutes_back: How many minutes of bars to fetch

    Returns:
        List of bars or None
    """
    print("\n" + "=" * 60)
    print(f"TEST 4: Fetch 1-Min Bars for {symbol}")
    print("=" * 60)

    headers = {
        "APCA-API-KEY-ID": API_KEY,
        "APCA-API-SECRET-KEY": API_SECRET
    }

    # Determine time window
    if end_time is None:
        end_time = datetime.now(PST)
    elif end_time.tzinfo is None:
        end_time = PST.localize(end_time)

    start_time = end_time - timedelta(minutes=minutes_back)

    # Convert to UTC for API
    start_utc = start_time.astimezone(UTC)
    end_utc = end_time.astimezone(UTC)

    start_str = start_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    end_str = end_utc.strftime("%Y-%m-%dT%H:%M:%SZ")

    print(f"   Time window (PST):")
    print(f"     Start: {start_time.strftime('%Y-%m-%d %H:%M:%S %Z')}")
    print(f"     End:   {end_time.strftime('%Y-%m-%d %H:%M:%S %Z')}")
    print(f"   Time window (UTC):")
    print(f"     Start: {start_str}")
    print(f"     End:   {end_str}")

    url = f"{BASE_URL}/stocks/{symbol}/bars"
    params = {
        "timeframe": "1Min",
        "start": start_str,
        "end": end_str,
        "adjustment": "split",
        "limit": 50
    }

    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(url, params=params, headers=headers) as response:
                if response.status == 200:
                    data = await response.json()
                    bars = data.get("bars", [])

                    if bars:
                        print(f"\n✅ Received {len(bars)} bars")
                        print(
                            f"\n   {'Timestamp (PST)':<22} {'Open':>10} {'High':>10} {'Low':>10} {'Close':>10} {'Volume':>12}")
                        print(f"   {'-' * 22} {'-' * 10} {'-' * 10} {'-' * 10} {'-' * 10} {'-' * 12}")

                        for bar in bars:
                            ts = datetime.fromisoformat(bar['t'].replace('Z', '+00:00'))
                            ts_pst = ts.astimezone(PST)
                            print(f"   {ts_pst.strftime('%Y-%m-%d %H:%M:%S'):<22} "
                                  f"{bar['o']:>10.2f} {bar['h']:>10.2f} {bar['l']:>10.2f} "
                                  f"{bar['c']:>10.2f} {bar['v']:>12,}")

                        return bars
                    else:
                        print(f"\n⚠️  No bars returned for this time window")
                        print(f"   Possible reasons:")
                        print(f"   - Market was closed during this time")
                        print(f"   - Weekend or holiday")
                        print(f"   - Time is before market open (6:30 AM PST)")
                        return []
                else:
                    print(f"❌ API returned status {response.status}")
                    text = await response.text()
                    print(f"   Response: {text[:200]}")
                    return None

    except Exception as e:
        print(f"❌ Error fetching bars: {e}")
        return None


# -----------------------------------------------------------------------
# EMA Calculation
# -----------------------------------------------------------------------

def calculate_ema(close: float, prev_ema: float, period: int = 300) -> float:
    """Calculate EMA for a single bar."""
    alpha = 2.0 / (period + 1)
    return close * alpha + prev_ema * (1 - alpha)


def test_ema_calculation(bars: list, seed_ema: float):
    """Test EMA calculation with real bars."""
    print("\n" + "=" * 60)
    print(f"TEST 5: EMA 300 Calculation")
    print("=" * 60)

    if not bars:
        print("⚠️  No bars to calculate EMA")
        return None

    print(f"   Starting EMA (seed): {seed_ema:.4f}")
    print(f"   Processing {len(bars)} bars...")
    print(f"\n   {'Bar #':>6} {'Time (PST)':<20} {'Close':>10} {'EMA 300':>12} {'Close > EMA':>14}")
    print(f"   {'-' * 6} {'-' * 20} {'-' * 10} {'-' * 12} {'-' * 14}")

    current_ema = seed_ema

    # Sort bars by timestamp
    sorted_bars = sorted(bars, key=lambda x: x.get('t', ''))

    for i, bar in enumerate(sorted_bars):
        close = float(bar['c'])
        current_ema = calculate_ema(close, current_ema, EMA_PERIOD)
        passes = close > current_ema

        # Parse timestamp for display
        ts = datetime.fromisoformat(bar['t'].replace('Z', '+00:00'))
        ts_pst = ts.astimezone(PST)

        print(
            f"   {i + 1:>6} {ts_pst.strftime('%H:%M:%S'):<20} {close:>10.2f} {current_ema:>12.4f} {'✅ YES' if passes else '❌ NO':>14}")

    final_close = float(sorted_bars[-1]['c'])

    print(f"\n   📊 Final Results:")
    print(f"      Last Close: ${final_close:.2f}")
    print(f"      Final EMA 300: ${current_ema:.4f}")
    print(f"      Difference: ${final_close - current_ema:.4f} ({((final_close / current_ema) - 1) * 100:.2f}%)")
    print(f"      Filter Result: {'✅ PASS (close > EMA)' if final_close > current_ema else '❌ FAIL (close <= EMA)'}")

    return {
        'final_ema': current_ema,
        'final_close': final_close,
        'passes_filter': final_close > current_ema
    }


# -----------------------------------------------------------------------
# End-to-End Test
# -----------------------------------------------------------------------

async def run_full_test():
    """Run complete end-to-end test."""

    # Determine test time
    if TEST_TIME:
        test_time = PST.localize(TEST_TIME) if TEST_TIME.tzinfo is None else TEST_TIME
        time_mode = "HISTORICAL"
    else:
        test_time = datetime.now(PST)
        time_mode = "LIVE"

    print("\n" + "=" * 60)
    print(f"  EMA SCREENER TEST - Symbol: {TEST_SYMBOL}")
    print(f"  Mode: {time_mode}")
    print(f"  Test Time: {test_time.strftime('%Y-%m-%d %H:%M:%S %Z')}")
    if TEST_TIME:
        print(f"  (Simulating a scan that would run at this time)")
    print("=" * 60)

    # Test 1: Database
    db_ok = test_database_connection()
    if not db_ok:
        print("\n⚠️  Continuing without database...")

    # Test 2: Fetch EMA seed (as of the test date)
    seed_data = None
    if db_ok:
        seed_data = fetch_ema_seed_from_db(TEST_SYMBOL, as_of_date=test_time)

    # Test 3: Alpaca connection
    alpaca_ok = await test_alpaca_connection()
    if not alpaca_ok:
        print("\n❌ Cannot continue without Alpaca API")
        return

    # Test 4: Fetch bars for the specific time window
    # For 6:44 AM test: fetch bars from 6:30 AM (market open) to 6:44 AM
    if TEST_TIME:
        # Calculate minutes since market open
        market_open = test_time.replace(hour=6, minute=30, second=0, microsecond=0)
        if test_time >= market_open:
            minutes_since_open = int((test_time - market_open).total_seconds() / 60)
            minutes_back = min(minutes_since_open, 15)  # Cap at 15 or time since open
        else:
            minutes_back = 15
        print(f"\n   📍 Fetching {minutes_back} minutes of bars ending at {test_time.strftime('%H:%M')} PST")
    else:
        minutes_back = 15

    bars = await fetch_1min_bars(TEST_SYMBOL, end_time=test_time, minutes_back=minutes_back)

    # Test 5: EMA calculation
    if bars and seed_data:
        result = test_ema_calculation(bars, seed_data['ema_300'])

        print("\n" + "=" * 60)
        print("  FINAL SUMMARY")
        print("=" * 60)
        print(f"   Symbol: {TEST_SYMBOL}")
        print(f"   Test Time: {test_time.strftime('%Y-%m-%d %H:%M:%S %Z')}")
        print(f"   Seed EMA 300 (from DB): {seed_data['ema_300']:.4f} (date: {seed_data['session_date']})")
        print(f"   Bars processed: {len(bars)}")
        if result:
            print(f"   Final EMA 300: {result['final_ema']:.4f}")
            print(f"   Current Close: ${result['final_close']:.2f}")
            print(f"   Screening Result: {'✅ PASSES FILTER' if result['passes_filter'] else '❌ DOES NOT PASS'}")

    elif bars and not seed_data:
        print("\n⚠️  No seed EMA from database - calculating from scratch")
        print("   (This would require more historical bars for accuracy)")

        # Use first bar's close as initial seed (not ideal but works for testing)
        if len(bars) > 0:
            initial_seed = float(bars[0]['c'])
            print(f"   Using first bar close as seed: {initial_seed}")
            result = test_ema_calculation(bars, initial_seed)
    else:
        print("\n⚠️  No bars available for this time window")
        if TEST_TIME:
            print(f"   The market may have been closed on {test_time.strftime('%Y-%m-%d')}")
            print(f"   Or the time {test_time.strftime('%H:%M')} is before market open (6:30 AM PST)")

    print("\n" + "=" * 60)
    print("  TEST COMPLETE")
    print("=" * 60)


# -----------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------

if __name__ == "__main__":
    print("\n🚀 Starting EMA Screener Test...")
    print(f"   Test Symbol: {TEST_SYMBOL}")
    print(f"   EMA Period: {EMA_PERIOD}")

    if TEST_TIME:
        print(f"   Test Mode: HISTORICAL")
        print(f"   Test Time: {TEST_TIME.strftime('%Y-%m-%d %H:%M:%S')} PST")
    else:
        print(f"   Test Mode: LIVE (current time)")

    asyncio.run(run_full_test())