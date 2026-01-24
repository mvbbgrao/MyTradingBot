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
"""

import asyncio
import aiohttp
import psycopg2
from psycopg2.extras import RealDictCursor
from datetime import datetime, timedelta, time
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
    DATABASE_PATH = os.getenv("MARKET_DATA_PG_DSN", "dbname=market_data user=postgres password=admin host=localhost port=5432")
    API_KEY = os.getenv("APCA_API_KEY_ID", "")
    API_SECRET = os.getenv("APCA_API_SECRET_KEY", "")
    BASE_URL = os.getenv("APCA_API_BASE_URL", "https://data.alpaca.markets/v2")
    print("✅ Loaded config from environment variables")

# Test symbol
TEST_SYMBOL = "AA"
EMA_PERIOD = 300

# Timezone
PST = pytz.timezone('US/Pacific')
UTC = pytz.UTC


# -----------------------------------------------------------------------
# Database Functions
# -----------------------------------------------------------------------

def test_database_connection():
    """Test PostgreSQL connection."""
    print("\n" + "="*60)
    print("TEST 1: Database Connection")
    print("="*60)
    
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


def fetch_ema_seed_from_db(symbol: str):
    """Fetch EMA 300 seed from ema_1min_daily table."""
    print("\n" + "="*60)
    print(f"TEST 2: Fetch EMA Seed for {symbol}")
    print("="*60)
    
    try:
        conn = psycopg2.connect(DATABASE_PATH)
        cur = conn.cursor(cursor_factory=RealDictCursor)
        
        # First, check if table exists
        cur.execute("""
            SELECT EXISTS (
                SELECT FROM information_schema.tables 
                WHERE table_name = 'ema_1min_daily'
            );
        """)
        table_exists = cur.fetchone()['exists']
        
        if not table_exists:
            print(f"⚠️  Table 'ema_1min_daily' does not exist")
            print("   You need to run the data collector first to populate this table")
            cur.close()
            conn.close()
            return None
        
        # Fetch the most recent EMA 300 for the symbol
        cur.execute("""
            SELECT symbol, session_date, ema_300, session_close, bar_count
            FROM ema_1min_daily
            WHERE symbol = %s
              AND ema_300 IS NOT NULL
            ORDER BY session_date DESC
            LIMIT 5
        """, (symbol,))
        
        rows = cur.fetchall()
        
        if rows:
            print(f"✅ Found {len(rows)} EMA records for {symbol}")
            print(f"\n   Recent EMA 300 values:")
            print(f"   {'Date':<12} {'EMA 300':>12} {'Close':>12} {'Bars':>6}")
            print(f"   {'-'*12} {'-'*12} {'-'*12} {'-'*6}")
            
            for row in rows:
                print(f"   {str(row['session_date']):<12} {row['ema_300']:>12.4f} {row['session_close']:>12.4f} {row['bar_count']:>6}")
            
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
    print("\n" + "="*60)
    print("TEST 3: Alpaca API Connection")
    print("="*60)
    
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


async def fetch_1min_bars(symbol: str, minutes_back: int = 15):
    """Fetch recent 1-minute bars from Alpaca."""
    print("\n" + "="*60)
    print(f"TEST 4: Fetch 1-Min Bars for {symbol}")
    print("="*60)
    
    headers = {
        "APCA-API-KEY-ID": API_KEY,
        "APCA-API-SECRET-KEY": API_SECRET
    }
    
    # Calculate start time
    now = datetime.now(PST)
    start_time = now - timedelta(minutes=minutes_back)
    start_utc = start_time.astimezone(UTC)
    start_str = start_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    
    print(f"   Fetching bars from: {start_time.strftime('%Y-%m-%d %H:%M:%S %Z')}")
    print(f"   Current time: {now.strftime('%Y-%m-%d %H:%M:%S %Z')}")
    
    url = f"{BASE_URL}/stocks/{symbol}/bars"
    params = {
        "timeframe": "1Min",
        "start": start_str,
        "limit": 20
    }
    
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(url, params=params, headers=headers) as response:
                if response.status == 200:
                    data = await response.json()
                    bars = data.get("bars", [])
                    
                    if bars:
                        print(f"✅ Received {len(bars)} bars")
                        print(f"\n   {'Timestamp (PST)':<22} {'Open':>10} {'High':>10} {'Low':>10} {'Close':>10} {'Volume':>12}")
                        print(f"   {'-'*22} {'-'*10} {'-'*10} {'-'*10} {'-'*10} {'-'*12}")
                        
                        for bar in bars[-10:]:  # Show last 10
                            ts = datetime.fromisoformat(bar['t'].replace('Z', '+00:00'))
                            ts_pst = ts.astimezone(PST)
                            print(f"   {ts_pst.strftime('%Y-%m-%d %H:%M:%S'):<22} "
                                  f"{bar['o']:>10.2f} {bar['h']:>10.2f} {bar['l']:>10.2f} "
                                  f"{bar['c']:>10.2f} {bar['v']:>12,}")
                        
                        return bars
                    else:
                        print(f"⚠️  No bars returned (market may be closed)")
                        print(f"   This is normal outside market hours (6:30 AM - 1:00 PM PST)")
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
    print("\n" + "="*60)
    print(f"TEST 5: EMA 300 Calculation")
    print("="*60)
    
    if not bars:
        print("⚠️  No bars to calculate EMA")
        return None
    
    print(f"   Starting EMA (seed): {seed_ema:.4f}")
    print(f"   Processing {len(bars)} bars...")
    print(f"\n   {'Bar #':>6} {'Close':>10} {'EMA 300':>12} {'Close > EMA':>14}")
    print(f"   {'-'*6} {'-'*10} {'-'*12} {'-'*14}")
    
    current_ema = seed_ema
    
    # Sort bars by timestamp
    sorted_bars = sorted(bars, key=lambda x: x.get('t', ''))
    
    for i, bar in enumerate(sorted_bars):
        close = float(bar['c'])
        current_ema = calculate_ema(close, current_ema, EMA_PERIOD)
        passes = close > current_ema
        
        print(f"   {i+1:>6} {close:>10.2f} {current_ema:>12.4f} {'✅ YES' if passes else '❌ NO':>14}")
    
    final_close = float(sorted_bars[-1]['c'])
    
    print(f"\n   📊 Final Results:")
    print(f"      Last Close: ${final_close:.2f}")
    print(f"      Final EMA 300: ${current_ema:.4f}")
    print(f"      Difference: ${final_close - current_ema:.4f}")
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
    print("\n" + "="*60)
    print(f"  EMA SCREENER TEST - Symbol: {TEST_SYMBOL}")
    print(f"  Time: {datetime.now(PST).strftime('%Y-%m-%d %H:%M:%S %Z')}")
    print("="*60)
    
    # Test 1: Database
    db_ok = test_database_connection()
    if not db_ok:
        print("\n⚠️  Continuing without database...")
    
    # Test 2: Fetch EMA seed
    seed_data = None
    if db_ok:
        seed_data = fetch_ema_seed_from_db(TEST_SYMBOL)
    
    # Test 3: Alpaca connection
    alpaca_ok = await test_alpaca_connection()
    if not alpaca_ok:
        print("\n❌ Cannot continue without Alpaca API")
        return
    
    # Test 4: Fetch bars
    bars = await fetch_1min_bars(TEST_SYMBOL, minutes_back=20)
    
    # Test 5: EMA calculation
    if bars and seed_data:
        result = test_ema_calculation(bars, seed_data['ema_300'])
        
        print("\n" + "="*60)
        print("  FINAL SUMMARY")
        print("="*60)
        print(f"   Symbol: {TEST_SYMBOL}")
        print(f"   Seed EMA 300 (from DB): {seed_data['ema_300']:.4f}")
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
        print("\n⚠️  No bars available - market may be closed")
        print("   Try running this test during market hours (6:30 AM - 1:00 PM PST)")
    
    print("\n" + "="*60)
    print("  TEST COMPLETE")
    print("="*60)


# -----------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------

if __name__ == "__main__":
    print("\n🚀 Starting EMA Screener Test...")
    print(f"   Test Symbol: {TEST_SYMBOL}")
    print(f"   EMA Period: {EMA_PERIOD}")
    
    asyncio.run(run_full_test())
